#pragma once
#include "transcript.cuh"

namespace q3 {
G void move_fields(E* dst,const E* src,int n){
    for(int i=gid();i<n;i+=stride())dst[i]=src[i];
}
inline void copy(Program& p,E* dst,const E* src,int n){
    move_fields<<<blocks(n),256,0,p.s>>>(dst,src,n);
}
template<int C> G void pairs(E* dst,const E* table,int n,const E* r){
    for(int i=gid();i<n;i+=stride()){
        auto q=table+2*C*i;
        #pragma unroll
        for(int j=0;j<C;j++)dst[C*i+j]=fold(q[j],q[C+j],*r);
    }
}
template<int C> G void product_message(E* dst,const E* table,int n){
    E v[C]{};
    for(int i=gid();i<n;i+=stride()){
        auto a=table+2*C*i,b=a+C;
        E x=a[0]*a[1],z=(b[0]-a[0])*(b[1]-a[1]);
        if constexpr(C==2){
            addto(v[0],x);addto(v[1],z);
        }else{
            E d=b[2]-a[2],y=b[0]*b[1]-x-z;
            addto(v[0],x*a[2]);addto(v[1],z*a[2]+y*d);addto(v[2],z*d);
        }
    }
    sums(v,dst+C*blockIdx.x);
}
struct Last {E *point,*values;};
// Every rectangular column has the same number of variables. Hence no
// adjacent pair crosses a column boundary until the last round is over.
template<int C> Last batch(Program& p,E* data,int cols,int bits,bool send=true,E* scratch=nullptr){
    Scope temp(p.a);
    int n=cols<<bits;
    E* buf=scratch?scratch:p.a.get<E>(size_t(n/2)*C);
    E* partial=p.a.get<E>(32768*C);
    E* point=p.coins+p.nc;
    for(;n>cols;n/=2){
        auto out=p.emit(C);
        int grid=blocks(n/2);
        product_message<C><<<grid,256,0,p.s>>>(grid==1?out:partial,data,n/2);
        if(grid>1)p.total<C>(out,partial,grid);
        auto coin=p.draw();
        pairs<C><<<grid,256,0,p.s>>>(buf,data,n/2,coin);
        std::swap(buf,data);
    }
    E* last=send?p.emit(cols*C):nullptr;
    if(send)copy(p,last,data,cols*C);
    return {point,last};
}

// The two forms of tree nodes are ordinary products and sums of two
// fractions whose denominator is left unexpanded.
template<int C> G void ascend(E* out,const E* x,int count){
    for(int i=gid();i<count;i+=stride()){
        auto q=x+2*C*i;
        if constexpr(C==1)out[i]=q[0]*q[1];
        else{
            out[2*i]=q[0]*q[3]+q[1]*q[2];
            out[2*i+1]=q[1]*q[3];
        }
    }
}
template<int C> D E merge_pair(const E* a,E tag){
    if constexpr(C==1)return a[0]*a[1];
    else return a[0]*a[3]+a[1]*(a[2]+tag*a[3]);
}
struct Suffix{
    const E* low;
    const E* high;
    int bits;
    D E at(int i)const{
        return high?low[i&((1<<bits)-1)]*high[i>>bits]:low[i];
    }
};
// F3957-F3964. The next equality functional uses the value before
// multiplication by the prefix. Its only exceptional coordinate is zero.
struct Carry {E left,right,curve,prefix,inv[32];};
// All suffixes of one half fit in fewer than twice its full table.
// Index from the end of the half, with entry 1 for the empty suffix.
G void suffixes(E* buf,const E* point,int lo,int hi,Carry* st,Mail* mail){
    int k=gid();
    if(st&&k>0&&k<lo+hi)st->inv[k]=zero(point[k])?E{}:reciprocal(point[k],&mail->err);
    int n=2<<lo;
    for(int i=gid();i<n+(2<<hi);i+=stride()){
        bool upper=i>=n;
        int j=i-(upper?n:0);
        if(!j)continue;
        int b=31-__clz(j);
        buf[i]=chi(point+(upper?lo+hi:lo)-b,b,j);
    }
}
template<int C> G void layer_message(E* out,const E* v,int n,const E* mix,Suffix eq){
    E y[3]{};
    E tag=C==2?*mix:E{};
    for(int i=gid();i<n;i+=stride()){
        auto l=v+4*C*i,r=l+2*C;
        E diff[2*C];
        #pragma unroll
        for(int j=0;j<2*C;j++)diff[j]=r[j]-l[j];
        E w=eq.at(i);
        addto(y[0],w*merge_pair<C>(l,tag));
        addto(y[1],w*merge_pair<C>(r,tag));
        addto(y[2],w*merge_pair<C>(diff,tag));
    }
    sums(y,out+3*blockIdx.x);
}
// F0721/F0722. The preceding pair has exactly this suffix. Read
// the two unmixed records, since a new projection uses a fresh tag.
struct Poles {
    const E *a,*b,*u;
    D E c()const{return fold(*a,*b,*u);}
};
template<int C> G void first_difference(E* out,const E* v,int n,const E* mix,Suffix eq){
    E sum{},tag=C==2?*mix:E{};
    for(int i=gid();i<n;i+=stride()){
        auto l=v+4*C*i,r=l+2*C;
        E d[2*C];
        #pragma unroll
        for(int j=0;j<2*C;j++)d[j]=r[j]-l[j];
        addto(sum,eq.at(i)*merge_pair<C>(d,tag));
    }
    E total=all(sum);
    if(!threadIdx.x)out[blockIdx.x]=total;
}
// F3939. The raw factor difference has no pole. Vacant cells have
// zero key and weight, not zero factors.
G void factor_difference(E* out,const E* sites,int n,const E* tag,Suffix eq){
    E sum{};
    for(int i=gid();i<n;i+=stride()){
        auto v=sites+4*i;
        E delta=v[0]-v[2];
        addto(sum,eq.at(i)*(delta*(v[3]-v[1]+*tag*delta)));
    }
    E total=all(sum);
    if(!threadIdx.x)out[blockIdx.x]=total;
}
// F3942. Fold the raw key and weight first. Write only the folded factors.
G void factor_fold(E* out,const E* sites,int n,const E* tag,const E* r,Poles z){
    E c=z.c(),shift=*z.a+*z.b-c;
    for(int i=gid();i<n;i+=stride()){
        auto v=sites+4*i;
        E key=fold(v[0],v[2],*r),w=fold(v[1],v[3],*r);
        out[2*i]=c-key;
        out[2*i+1]=w+*tag*(shift-key);
    }
}
D void cubic(E* out,E a,E b,E l,E r,E d,E extra){
    out[0]=a*(l+extra);out[1]=a*d+b*(r-l-d);out[2]=b*d;
}
template<int C> G void first_round(E* out,const E* in,int n,const E* point,const E* ends,
                                     const E* tag,Poles z,Carry* st){
    E sum{};
    for(int i=threadIdx.x;i<n;i+=blockDim.x)addto(sum,in[i]);
    E d=all(sum);
    if(threadIdx.x)return;
    E l=ends[0],r=ends[C],extra{};
    if constexpr(C==2){
        l=l+*tag*ends[1];r=r+*tag*ends[3];
        if(z.a){
            // F3940/F3941. Factorization subtracts a common public constant.
            E c=z.c();
            extra=neg(*tag*(*z.a-c)*(*z.b-c));
        }
    }
    E a=ONE-*point;
    cubic(out,a,*point-a,l,r,d,extra);
    if(st){st->left=l+extra;st->right=r+extra;st->curve=d;st->prefix=ONE;}
}
template<int C> inline void first(Program& p,E* part,int grid,const E* point,
                                  const E* tag=nullptr,Poles z={},Carry* st=nullptr){
    auto ends=p.fields+p.nf-2*C;
    first_round<C><<<1,grid<32?32:256,0,p.s>>>(p.emit(3),part,grid,point,ends,tag,z,st);
}
struct WordPoles {E v,variance;};
G void interpolate(WordPoles* g,const E* z,const E* t,const E* u){
    E v=fold(*z,*t,*u),s=fold((*z)*(*z),(*t)*(*t),*u);
    *g={v,s-v*v};
}
G void gkr_round(E* out,const E* in,int n,const E* original,const E* point,int k,
                                 const WordPoles* g){
    E vals[3]{};
    for(int i=threadIdx.x;i<n;i+=blockDim.x){
        #pragma unroll
        for(int j=0;j<3;j++)addto(vals[j],in[3*i+j]);
    }
    __shared__ E v[3];
    sums(vals,v);
    __syncthreads();
    if(!threadIdx.x){
        E pref=ONE;
        for(int j=0;j<k;j++)pref=pref*fold(ONE-original[j],original[j],point[j]);
        E a=(ONE-original[k])*pref,b=original[k]*pref-a;
        cubic(out,a,b,v[0],v[1],v[2],g?g->variance:E{});
    }
}
enum Source {Fields,Words,Sites,Parents};
template<int C> D E combined(const E* v){
    if constexpr(C==1)return v[0]*v[1];
    else return v[0]*v[3]+v[1]*v[2];
}
// Consume one challenge. Two adjacent folded records, each with both
// child lanes, form exactly one item of the following message.
template<int C,Source Kind> G void next_pairs(E* dst,E* part,const E* v,const W* word,
        int n,const E* coin,const E* x,Suffix eq,const E* tag,Poles z,const WordPoles* g){
    E sum[2]{};
    E r=*coin,c{},shift{};
    if constexpr(Kind==Sites){c=z.c();shift=*z.a+*z.b-c;}
    bool right=zero(*x);
    for(int i=gid();i<n;i+=stride()){
        E a[4*C];
        #pragma unroll
        for(int j=0;j<2;j++){
            E* u=a+2*C*j;
            int off=(2*i+j)*4*C;
            if constexpr(Kind==Sites){
                E key=fold(v[off],v[off+2],r),wt=fold(v[off+1],v[off+3],r);
                u[0]=c-key;u[1]=wt+*tag*(shift-key);
            }else if constexpr(Kind==Parents){
                // 2*i+j names an eight-word group below the pole bit.
                E pole=(2*i<n)?*z.a:*z.b;
                auto p=word+8*((2*i+j)&(n-1));
                #pragma unroll
                for(int k=0;k<2;k++){
                    I lo=p[2*k],hi=p[2*k+1],a=p[2*k+4],b=p[2*k+5];
                    E base=pole*pole-times(pole,lo+hi)+num(lo*hi);
                    E delta=num(a*b-lo*hi)-times(pole,a+b-lo-hi);
                    u[k]=base+r*delta;
                }
            }else if constexpr(Kind==Words){
                #pragma unroll
                for(int k=0;k<2;k++){
                    I lo=word[off+k],hi=word[off+2+k];
                    u[k]=g->v-num(lo)-times(r,hi-lo);
                }
            }else{
                #pragma unroll
                for(int k=0;k<2*C;k++)u[k]=fold(v[off+k],v[off+2*C+k],r);
                if constexpr(C==2)if(tag)addto(u[2],*tag*u[3]);
            }
        }
        #pragma unroll
        for(int j=0;j<4*C;j++)dst[4*C*i+j]=a[j];
        E w=eq.at(i);
        addto(sum[0],w*(right?combined<C>(a+2*C):combined<C>(a)));
        #pragma unroll
        for(int j=0;j<2*C;j++)a[j]=a[2*C+j]-a[j];
        addto(sum[1],w*combined<C>(a));
    }
    sums(sum,part+2*blockIdx.x);
}
G void carry_round(E* out,const E* part,int n,const E* original,const E* coin,int j,
                   const WordPoles* g,Carry* st){
    E sum[2]{};
    for(int i=threadIdx.x;i<n;i+=blockDim.x){
        addto(sum[0],part[2*i]);addto(sum[1],part[2*i+1]);
    }
    __shared__ E v[2];
    sums(sum,v);
    __syncthreads();
    if(threadIdx.x)return;
    E t=*coin,y=original[j-1],x=original[j];
    E s=fold(st->left,st->right,t)+t*(t-ONE)*st->curve;
    E pref=st->prefix*fold(ONE-y,y,t);
    E u=v[0]+(g?g->variance:E{});
    E l=zero(x)?s:u,r=zero(x)?u:u+(s-u)*st->inv[j];
    E a=pref*(ONE-x);
    cubic(out,a,pref*x-a,l,r,v[1],E{});
    st->left=l;st->right=r;st->curve=v[1];st->prefix=pref;
}
template<int C> G void close_layer(E* out,const E* v,const E* coin,const E* tag){
    E u[2*C];
    #pragma unroll
    for(int i=0;i<2*C;i++)u[i]=fold(v[i],v[2*C+i],*coin);
    if constexpr(C==2)u[2]=u[2]-*tag*u[3];
    #pragma unroll
    for(int i=0;i<2*C;i++)out[i]=u[i];
}
// Round zero is bound before entry. The last draw has no next message.
template<int C> inline E* continue_layer(Program& p,Carry* st,E* v,E* part,int n,
        const E* point,E* eq,const E* tag,const E* sites,Poles z,
        const W* word=nullptr,const WordPoles* g=nullptr){
    int lo=n/2,hi=n-lo;
    auto upper=eq+(2<<lo);
    for(int j=1;j<n;j++){
        int m=1<<(n-j-1),grid=blocks(m);
        Suffix suffix=j+1<lo?Suffix{eq+(1<<(lo-j-1)),upper+(1<<hi),lo-j-1}:
                            Suffix{upper+m,nullptr,0};
        auto dst=v-size_t(4*C)*m;
        auto coin=p.draw();
        if(j==1&&word&&!g){
            next_pairs<1,Parents><<<grid,256,0,p.s>>>(dst,part,nullptr,word,m,coin,point+j,suffix,nullptr,z,nullptr);
        }else if(j==1&&word){
            next_pairs<1,Words><<<grid,256,0,p.s>>>(dst,part,nullptr,word,m,coin,point+j,suffix,nullptr,z,g);
        }else if(j==1&&sites){
            next_pairs<1,Sites><<<grid,256,0,p.s>>>(dst,part,sites,nullptr,m,coin,point+j,suffix,tag,z,nullptr);
        }else{
            next_pairs<C,Fields><<<grid,256,0,p.s>>>(dst,part,v,nullptr,m,coin,point+j,suffix,j==1?tag:nullptr,z,nullptr);
        }
        carry_round<<<1,grid<32?32:256,0,p.s>>>(p.emit(3),part,grid,point,coin,j,g,st);
        v=dst;
    }
    auto dst=v-2*C;
    close_layer<C><<<1,1,0,p.s>>>(dst,v,p.draw(),tag);
    return dst;
}
G void prepend(E* dst,const E* src,int n){
    int i=threadIdx.x;
    if(i<=n)dst[i]=src[i?i-1:n];
}
// Store a complete tree at its standard heap indices. After a level's
// claim is checked its ancestors are dead and can hold this level's folds.
template<int C> E* descend_layer(Program& p,E* heap,const E* point,int n,const E* tag,bool child,
                                const E* sites=nullptr,Poles z={}){
    Scope tmp(p.a);
    auto v=heap+size_t(2*C)*(1<<n);
    auto r=p.coins+p.nc;
    int lo=n/2,hi=n-lo;
    E *eq=p.a.get<E>((2<<lo)+(2<<hi)),*upper=eq+(2<<lo);
    auto st=p.h.fuse&&n>=2?p.a.get<Carry>(1):nullptr;
    if(n)suffixes<<<blocks((2<<lo)+(2<<hi)),256,0,p.s>>>(eq,point,lo,hi,st,p.mail);
    auto part=p.a.get<E>(3*32768);
    for(int j=0;j<n;j++){
        int m=1<<(n-j-1),grid=blocks(m);
        Suffix suffix=j+1<lo?Suffix{eq+(1<<(lo-j-1)),upper+(1<<hi),lo-j-1}:
                            Suffix{upper+m,nullptr,0};
        auto dst=v-size_t(2*C)*m;
        if(!j && sites){
            factor_difference<<<grid,256,0,p.s>>>(part,sites,m,tag,suffix);
            first<2>(p,part,grid,point,tag,z,st);
            if(st){v=continue_layer<C>(p,st,v,part,n,point,eq,tag,sites,z);break;}
            factor_fold<<<grid,256,0,p.s>>>(dst,sites,m,tag,p.draw(),z);
        }else{
            if(!j){
                first_difference<C><<<grid,256,0,p.s>>>(part,v,m,tag,suffix);
                first<C>(p,part,grid,point,tag,{},st);
                if(st){v=continue_layer<C>(p,st,v,part,n,point,eq,tag,nullptr,{});break;}
            }else{
                layer_message<C><<<grid,256,0,p.s>>>(part,v,m,tag,suffix);
                gkr_round<<<1,grid<32?32:256,0,p.s>>>(p.emit(3),part,grid,point,r,j,nullptr);
            }
            pairs<2*C><<<grid,256,0,p.s>>>(dst,v,m,p.draw());
        }
        v=dst;
    }
    copy(p,p.emit(2*C),v,2*C);
    if(!child)return r;
    p.draw();
    auto next=p.grab(n+1);
    prepend<<<1,32,0,p.s>>>(next,r,n);
    return next;
}
template<int C> E* descend(Program& p,E* heap,int depth){
    constexpr int root=C==1?2:1;
    for(int i=depth-1;i>=0;i--){
        int m=root<<i;
        ascend<C><<<blocks(m),256,0,p.s>>>(heap+C*m,heap+2*C*m,m);
    }
    copy(p,p.emit(2),heap+2,2);
    E* point=C==1?p.draw():nullptr;
    for(int i=0;i<depth;i++){
        auto tag=C==1?nullptr:p.draw();
        point=descend_layer<C>(p,heap,point,i+(C==1),tag,true);
    }
    return point;
}
// The copy bit is still present all the way to the last round. Never
// write the two 16-byte fields per word at the bottom of the tree.
G void word_parents(E* out,const W* word,int n,const E* z,const E* t){
    E a=*z,b=*t,aa=a*a,bb=b*b;
    for(int i=gid();i<n;i+=stride()){
        I x=word[2*i],y=word[2*i+1];
        E c=num(x*y);
        out[i]=aa-times(a,x+y)+c;out[i+n]=bb-times(b,x+y)+c;
    }
}
// F3929/F3934. Only a signed product of widened differences remains.
G void word_difference(E* out,const W* word,int n,Suffix eq){
    E sum{};
    for(int i=gid();i<n;i+=stride()){
        const W* q=word+4*i;
        I a=q[0],b=q[1],c=q[2],d=q[3];
        addto(sum,times(eq.at(i),(c-a)*(d-b)));
    }
    E total=all(sum);
    if(!threadIdx.x)out[blockIdx.x]=total;
}
G void word_fold(E* out,const W* word,int n,const WordPoles* g,const E* r){
    for(int i=gid();i<n;i+=stride()){
        // The child bit is retained. The challenge folds the next bit.
        int j=4*(i/2)+(i&1);
        I a=word[j],b=word[j+2];
        out[i]=g->v-num(a)-times(*r,b-a);
    }
}
G void restore(E* two,E* part,const E* x,const WordPoles* g,const E* z,const E* t){
    E l=*z-g->v,r=*t-g->v,a=x[0],b=x[1];
    two[0]=a+l;two[1]=b+l;
    two[2]=a+r;two[3]=b+r;
    part[0]=two[0]*two[1];part[1]=two[2]*two[3];part[2]=(r-l)*(r-l);
}
// Fold the pole coordinate out of the first message only (F3966-F3972).
// The next fold regenerates both actual slices from the packed words.
D E pair_product(E z,E square,I a,I b){
    return square-times(z,a+b)+num(a*b);
}
G void four_words(E* out,const W* word,int n,const E* z,const E* t){
    E l=*z,r=*t,ll=l*l,rr=r*r;
    for(int i=gid();i<n;i+=stride()){
        auto p=word+4*i;
        I a=p[0],b=p[1],c=p[2],d=p[3];
        out[i]=pair_product(l,ll,a,b)*pair_product(l,ll,c,d);
        out[i+n]=pair_product(r,rr,a,b)*pair_product(r,rr,c,d);
    }
}
G void pair_curve(E* out,const W* word,int n,Suffix eq,Poles poles){
    E part[3]{};
    for(int i=gid();i<n;i+=stride()){
        auto p=word+8*i;
        I a=p[0],b=p[1],c=p[2],d=p[3],f=p[4],g=p[5],h=p[6],j=p[7];
        I u=f+g-a-b,v=h+j-c-d,l=f*g-a*b,r=h*j-c*d;
        // A signed 64-bit product can overflow even when both inputs
        // are differences of 16-bit products. Magnitude < 2^64-59.
        U mul=U(l<0?-l:l)*U(r<0?-r:r);
        if((l<0)!=(r<0))mul=sub(0,mul);
        E w=eq.at(i);
        addto(part[0],E{reduce(wide(w.c0,mul)),reduce(wide(w.c1,mul))});
        addto(part[1],times(w,l*v+r*u));
        addto(part[2],times(w,u*v));
    }
    __shared__ E v[3];
    sums(part,v);
    __syncthreads();
    if(!threadIdx.x){
        E a=*poles.a,b=*poles.b;
        out[blockIdx.x]=v[0]-poles.c()*v[1]+fold(a*a,b*b,*poles.u)*v[2];
    }
}
inline E* parent_layer(Program& p,E* heap,const W* word,const E* point,int n,Poles poles){
    Scope tmp(p.a);
    auto r=p.coins+p.nc;
    int lo=n/2,hi=n-lo,m=1<<(n-2),grid=blocks(m);
    auto eq=p.a.get<E>((2<<lo)+(2<<hi));
    auto st=p.a.get<Carry>(1);
    suffixes<<<blocks((2<<lo)+(2<<hi)),256,0,p.s>>>(eq,point,lo,hi,st,p.mail);
    auto part=p.a.get<E>(2*32768);
    // Omit point[0] (current round) and point[n-1] (pole).
    Suffix short_eq{p.eq(point+1,lo-1),p.eq(point+lo,hi-1),lo-1};
    pair_curve<<<grid,256,0,p.s>>>(part,word,m,short_eq,poles);
    first<1>(p,part,grid,point,nullptr,{},st);
    auto v=continue_layer<1>(p,st,heap+(2<<n),part,n,point,eq,nullptr,nullptr,poles,word);
    copy(p,p.emit(2),v,2);
    p.draw();
    auto next=p.grab(n+1);
    prepend<<<1,32,0,p.s>>>(next,r,n);
    return next;
}
inline E* word_layer(Program& p,const W* word,int depth,const E* z,const E* t){
    Scope tmp(p.a);
    int n=1<<depth,d=depth-1;
    int count=p.h.rebuild?n:2*n;
    auto heap=p.a.get<E>(count);
    E* point;
    if(p.h.rebuild){
        four_words<<<blocks(n/4),256,0,p.s>>>(heap+n/2,word,n/4,z,t);
        auto prev=descend<1>(p,heap,d-1);
        point=parent_layer(p,heap,word,prev,d,Poles{z,t,prev+d-1});
    }else{
        word_parents<<<blocks(n/2),256,0,p.s>>>(heap+n,word,n/2,z,t);
        point=descend<1>(p,heap,d);
    }
    auto g=p.a.get<WordPoles>(1);
    interpolate<<<1,1,0,p.s>>>(g,z,t,point+d);
    auto r=p.coins+p.nc;
    int lo=d/2,hi=d-lo;
    E *eq=p.a.get<E>((2<<lo)+(2<<hi)),*upper=eq+(2<<lo);
    auto st=p.h.fuse?p.a.get<Carry>(1):nullptr;
    suffixes<<<blocks((2<<lo)+(2<<hi)),256,0,p.s>>>(eq,point,lo,hi,st,p.mail);
    auto part=p.a.get<E>(3*32768);
    auto v=heap+count;
    for(int j=0;j<d;j++){
        int m=1<<(d-j-1),grid=blocks(m);
        Suffix suffix=j+1<lo?Suffix{eq+(1<<(lo-j-1)),upper+(1<<hi),lo-j-1}:
                            Suffix{upper+m,nullptr,0};
        auto dst=v-2*m;
        if(!j){
            word_difference<<<grid,256,0,p.s>>>(part,word,m,suffix);
            first<1>(p,part,grid,point,nullptr,{},st);
            if(st){v=continue_layer<1>(p,st,v,part,d,point,eq,nullptr,nullptr,{},word,g);break;}
            word_fold<<<blocks(2*m),256,0,p.s>>>(dst,word,2*m,g,p.draw());
        }else{
            layer_message<1><<<grid,256,0,p.s>>>(part,v,m,nullptr,suffix);
            gkr_round<<<1,grid<32?32:256,0,p.s>>>(p.emit(3),part,grid,point,r,j,g);
            pairs<2><<<grid,256,0,p.s>>>(dst,v,m,p.draw());
        }
        v=dst;
    }
    // F3933. Recover both actual endpoints for the pole round and its terminal.
    restore<<<1,1,0,p.s>>>(heap,part,v,g,z,t);
    gkr_round<<<1,32,0,p.s>>>(p.emit(3),part,1,point,r,d,nullptr);
    auto coin=p.draw();
    pairs<2><<<1,32,0,p.s>>>(p.emit(2),heap,1,coin);
    p.draw();
    auto next=p.grab(depth+1);
    prepend<<<1,32,0,p.s>>>(next,r,depth);
    return next;
}
struct Ranges {
    E* time;
    E* channel;
    int group;
    D E coeff(int w,int pos,Shape h)const{
        return time[w*h.n+pos/K]*channel[w/group*K+pos%K];
    }
};
G void word_times(E* a,const E* x,const E* tag,Shape h,int group,int d){
    for(int i=gid();i<h.n*group;i+=stride())
        a[i]=i%h.n<h.t?*tag*chi(x+10,d-10,i):E{};
}
inline Ranges ranges(Program& p){
    auto h=p.h;
    int group=std::min(1024,(1<<27)/h.m);
    int depth=bits(group*h.m),n=1<<depth;
    Ranges ret{p.a.get<E>(1024*h.n),p.a.get<E>(1024/group*K),group};
    auto a=p.draw();
    auto b=p.draw();
    E* end[8];
    for(int i=0;i<1024/group;i++)
        end[i]=word_layer(p,p.x.word+i*n,depth,a,b);
    for(int i=0;i<1024/group;i++){
        auto tag=p.draw();
        word_times<<<blocks(h.n*group),256,0,p.s>>>(ret.time+i*h.n*group,end[i],tag,h,group,depth);
        expand_eq<<<4,256,0,p.s>>>(ret.channel+i*K,end[i],10,K);
    }
    GPU(cudaGetLastError());
    return ret;
}
} // namespace q3
