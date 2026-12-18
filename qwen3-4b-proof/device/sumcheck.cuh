#pragma once
#include "lead.cuh"

namespace q4 {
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
// F4365-F4368. The reader reconstructs the claim from the selected
// endpoint. No device prefix, inverse or running claim is required.
// All suffixes of one half fit in fewer than twice its full table.
// Index from the end of the half, with entry 1 for the empty suffix.
G void suffixes(E* buf,const E* point,int lo,int hi){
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
// The first curvature is independent of the old two endpoints.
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
// F4369 and F4371. The two ends are known even at the first count layer.
inline void first(Program& p,E* part,int grid){
    p.total<1>(p.emit(),part,grid);
}
struct WordPoles {E v,variance;};
G void interpolate(WordPoles* g,const E* z,const E* t,const E* u){
    E v=fold(*z,*t,*u),s=fold((*z)*(*z),(*t)*(*t),*u);
    *g={v,s-v*v};
}
G void separate_round(E* out,const E* in,int n,const E* x,const WordPoles* g){
    E vals[3]{};
    for(int i=threadIdx.x;i<n;i+=blockDim.x){
        #pragma unroll
        for(int j=0;j<3;j++)addto(vals[j],in[3*i+j]);
    }
    __shared__ E v[3];
    sums(vals,v);
    __syncthreads();
    if(!threadIdx.x){
        out[0]=v[zero(*x)?1:0]+(g?g->variance:E{});
        out[1]=v[2];
    }
}
// Absolute position relative to the first vocabulary slot. All source
// groups of eight words are aligned within a single marked or ordinary tile.
struct WordSlice {
    const W* low;
    const B* high;
    int start,count;
    D bool marked(int i)const{return unsigned(start+i)<unsigned(count);}
    D WordSlice operator+(int i)const{return {low+i,high,start+i,count};}
    D I operator[](int i)const{return low[i]+(marked(i)?int(high[start+i])<<16:0);}
    D E pole(E z,int i)const{return marked(i)?z-MARK:z;}
};
enum Source {Fields,Words,Sites,Parents};
template<int C> D E combined(const E* v){
    if constexpr(C==1)return v[0]*v[1];
    else return v[0]*v[3]+v[1]*v[2];
}
// Consume one challenge. Two adjacent folded records, each with both
// child lanes, form exactly one item of the following message.
template<int C,Source Kind> G void next_pairs(E* dst,E* part,const E* v,WordSlice word,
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
                auto p=word+8*((2*i+j)&(n-1));
                E pole=p.pole((2*i<n)?*z.a:*z.b,0);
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
                    u[k]=word.pole(g->v,off)-num(lo)-times(r,hi-lo);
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
G void selected_round(E* out,const E* part,int n,const WordPoles* g){
    E sum[2]{};
    for(int i=threadIdx.x;i<n;i+=blockDim.x){
        addto(sum[0],part[2*i]);addto(sum[1],part[2*i+1]);
    }
    __shared__ E v[2];
    sums(sum,v);
    __syncthreads();
    if(threadIdx.x)return;
    out[0]=v[0]+(g?g->variance:E{});
    out[1]=v[1];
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
template<int C> inline E* continue_layer(Program& p,E* v,E* part,int n,
        const E* point,E* eq,const E* tag,const E* sites,Poles z,
        WordSlice word={},const WordPoles* g=nullptr){
    int lo=n/2,hi=n-lo;
    auto upper=eq+(2<<lo);
    for(int j=1;j<n;j++){
        int m=1<<(n-j-1),grid=blocks(m);
        Suffix suffix=j+1<lo?Suffix{eq+(1<<(lo-j-1)),upper+(1<<hi),lo-j-1}:
                            Suffix{upper+m,nullptr,0};
        auto dst=v-size_t(4*C)*m;
        auto coin=p.draw();
        if(j==1&&word.low&&!g){
            next_pairs<1,Parents><<<grid,256,0,p.s>>>(dst,part,nullptr,word,m,coin,point+j,suffix,nullptr,z,nullptr);
        }else if(j==1&&word.low){
            next_pairs<1,Words><<<grid,256,0,p.s>>>(dst,part,nullptr,word,m,coin,point+j,suffix,nullptr,z,g);
        }else if(j==1&&sites){
            next_pairs<1,Sites><<<grid,256,0,p.s>>>(dst,part,sites,{},m,coin,point+j,suffix,tag,z,nullptr);
        }else{
            next_pairs<C,Fields><<<grid,256,0,p.s>>>(dst,part,v,{},m,coin,point+j,suffix,j==1?tag:nullptr,z,nullptr);
        }
        selected_round<<<1,grid<32?32:256,0,p.s>>>(p.emit(2),part,grid,g);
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
    bool fuse=n>=2;
    if(n)suffixes<<<blocks((2<<lo)+(2<<hi)),256,0,p.s>>>(eq,point,lo,hi);
    auto part=p.a.get<E>(3*32768);
    for(int j=0;j<n;j++){
        int m=1<<(n-j-1),grid=blocks(m);
        Suffix suffix=j+1<lo?Suffix{eq+(1<<(lo-j-1)),upper+(1<<hi),lo-j-1}:
                            Suffix{upper+m,nullptr,0};
        auto dst=v-size_t(2*C)*m;
        if(!j){
            if(sites)factor_difference<<<grid,256,0,p.s>>>(part,sites,m,tag,suffix);
            else first_difference<C><<<grid,256,0,p.s>>>(part,v,m,tag,suffix);
            first(p,part,grid);
            if(fuse){v=continue_layer<C>(p,v,part,n,point,eq,tag,sites,z);break;}
            if(sites)factor_fold<<<grid,256,0,p.s>>>(dst,sites,m,tag,p.draw(),z);
            else pairs<2*C><<<grid,256,0,p.s>>>(dst,v,m,p.draw());
        }else{
            layer_message<C><<<grid,256,0,p.s>>>(part,v,m,tag,suffix);
            separate_round<<<1,grid<32?32:256,0,p.s>>>(p.emit(2),part,grid,point+j,nullptr);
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
// F3929/F3934. Only a signed product of widened differences remains.
G void word_difference(E* out,WordSlice word,int n,Suffix eq){
    E sum{};
    for(int i=gid();i<n;i+=stride()){
        auto q=word+4*i;
        I a=q[0],b=q[1],c=q[2],d=q[3];
        addto(sum,times(eq.at(i),(c-a)*(d-b)));
    }
    E total=all(sum);
    if(!threadIdx.x)out[blockIdx.x]=total;
}
// Fold the pole coordinate out of the first message only (F3966-F3972).
// The next fold regenerates both actual slices from the packed words.
D E pair_product(E z,E square,I a,I b){
    return square-times(z,a+b)+num(a*b);
}
G void four_words(E* out,WordSlice word,int n,const E* z,const E* t){
    for(int i=gid();i<n;i+=stride()){
        auto p=word+4*i;
        E l=p.pole(*z,0),r=p.pole(*t,0),ll=l*l,rr=r*r;
        I a=p[0],b=p[1],c=p[2],d=p[3];
        out[i]=pair_product(l,ll,a,b)*pair_product(l,ll,c,d);
        out[i+n]=pair_product(r,rr,a,b)*pair_product(r,rr,c,d);
    }
}
D E marked_product(E x){return {add(x.c1,x.c1),x.c0};}
G void pair_curve(E* out,WordSlice word,int n,Suffix eq,Poles poles){
    E part[3]{};
    for(int i=gid();i<n;i+=stride()){
        auto p=word+8*i;
        I a=p[0],b=p[1],c=p[2],d=p[3],f=p[4],g=p[5],h=p[6],j=p[7];
        I u=f+g-a-b,v=h+j-c-d,l=f*g-a*b,r=h*j-c*d;
        // F4326-F4328. The magnitude can now require 80 bits.
        U mul=reduce(wide(U(l<0?-l:l),U(r<0?-r:r)));
        if((l<0)!=(r<0))mul=sub(0,mul);
        E w=eq.at(i);
        E x{reduce(wide(w.c0,mul)),reduce(wide(w.c1,mul))};
        E y=times(w,l*v+r*u),z=times(w,u*v);
        if(p.marked(0)){
            // F4324. A grid-stride block can cross the mark boundary.
            E k=marked_product(z);
            addto(x,marked_product(y+k));
            addto(y,k+k);
        }
        addto(part[0],x);addto(part[1],y);addto(part[2],z);
    }
    __shared__ E v[3];
    sums(part,v);
    __syncthreads();
    if(!threadIdx.x){
        E a=*poles.a,b=*poles.b;
        out[blockIdx.x]=v[0]-poles.c()*v[1]+fold(a*a,b*b,*poles.u)*v[2];
    }
}
inline E* parent_layer(Program& p,E* heap,WordSlice word,const E* point,int n,Poles poles){
    Scope tmp(p.a);
    auto r=p.coins+p.nc;
    int lo=n/2,hi=n-lo,m=1<<(n-2),grid=blocks(m);
    auto eq=p.a.get<E>((2<<lo)+(2<<hi));
    suffixes<<<blocks((2<<lo)+(2<<hi)),256,0,p.s>>>(eq,point,lo,hi);
    auto part=p.a.get<E>(2*32768);
    // Omit point[0] (current round) and point[n-1] (pole).
    Suffix short_eq{p.eq(point+1,lo-1),p.eq(point+lo,hi-1),lo-1};
    pair_curve<<<grid,256,0,p.s>>>(part,word,m,short_eq,poles);
    first(p,part,grid);
    auto v=continue_layer<1>(p,heap+(2<<n),part,n,point,eq,nullptr,nullptr,poles,word);
    copy(p,p.emit(2),v,2);
    p.draw();
    auto next=p.grab(n+1);
    prepend<<<1,32,0,p.s>>>(next,r,n);
    return next;
}
inline E* word_layer(Program& p,WordSlice word,int depth,const E* z,const E* t){
    Scope tmp(p.a);
    int n=1<<depth,d=depth-1;
    size_t count=size_t(n);
    auto heap=p.a.get<E>(count);
    E* point;
    four_words<<<blocks(n/4),256,0,p.s>>>(heap+n/2,word,n/4,z,t);
    auto prev=descend<1>(p,heap,d-1);
    point=parent_layer(p,heap,word,prev,d,Poles{z,t,prev+d-1});
    auto g=p.a.get<WordPoles>(1);
    interpolate<<<1,1,0,p.s>>>(g,z,t,point+d);
    auto r=p.coins+p.nc;
    int lo=d/2,hi=d-lo;
    E *eq=p.a.get<E>((2<<lo)+(2<<hi)),*upper=eq+(2<<lo);
    suffixes<<<blocks((2<<lo)+(2<<hi)),256,0,p.s>>>(eq,point,lo,hi);
    auto part=p.a.get<E>(3*32768);
    int m=1<<(d-1),grid=blocks(m);
    Suffix suffix{eq+(1<<(lo-1)),upper+(1<<hi),lo-1};
    word_difference<<<grid,256,0,p.s>>>(part,word,m,suffix);
    first(p,part,grid);
    auto v=continue_layer<1>(p,heap+count,part,d,point,eq,nullptr,nullptr,{},word,g);
    copy(p,p.emit(2),v,2);
    p.draw();
    auto next=p.grab(depth);
    prepend<<<1,32,0,p.s>>>(next,r,d);
    return next;
}
// F4272–F4274. Key bits first, followed by five digit bits and one trial.
template<int WIDTH> G void count_leaves(E* out,const E* z,const S* source){
    constexpr int n=32<<WIDTH;
    for(int i=gid();i<2*n;i+=stride()){
        auto pair=z+(i>=n?2:0);
        E key=num(i&((1<<WIDTH)-1))+(WIDTH==20?MARK:E{});
        out[i]=pair[0]-pair[1]+times(pair[1]-key,source[i&(n-1)]);
    }
}
template<int WIDTH> inline E* count_layer(Program& p,const E* z,const S* data){
    Scope tmp(p.a);
    constexpr int n=64<<WIDTH;
    E* heap=p.a.get<E>(2*n);
    count_leaves<WIDTH><<<blocks(n),256,0,p.s>>>(heap+n,z,data);
    for(int m=n/2;m>=64;m>>=1)
        ascend<1><<<blocks(m),256,0,p.s>>>(heap+m,heap+2*m,m);
    copy(p,p.emit(64),heap+64,64);
    auto point=p.draw(6);
    for(int i=0;i<WIDTH;i++)
        point=descend_layer<1>(p,heap,point,6+i,nullptr,true);
    return point;
}
struct Ranges{
    const E *time[2],*lane[2],*poles,*count[2],*tag;
    E* plane;
    D E at(int p,int t,int k)const{return plane[p]*time[p>>11][t]*lane[p>>11][k];}
};
G void plane_weight(E* plane,const E* q,const E* tag){
    int i=gid();
    if(i<2048)plane[i]=*tag*chi(q,11,i);
}
inline Ranges ranges(Program& p,const S* source){
    auto z=p.draw(4);
    E* end[2];Ranges ret{};ret.poles=z;
    for(int i=0;i<2;i++){
        int start=i<<30;
        WordSlice word{p.x.word+start,p.x.high,start-WIDE*M,(WORDS-WIDE)*M};
        end[i]=word_layer(p,word,30,z,z+2);
    }
    ret.count[0]=count_layer<16>(p,z,source+CNT*M);
    ret.count[1]=count_layer<20>(p,z,source+CNT*M+NDIG);
    ret.tag=p.draw(4);
    ret.plane=p.a.get<E>(WORDS);
    for(int i=0;i<2;i++){
        ret.lane[i]=p.eq(end[i],9);
        ret.time[i]=p.eq(end[i]+9,10);
        plane_weight<<<8,256,0,p.s>>>(ret.plane+i*2048,end[i]+19,ret.tag+2+i);
    }
    GPU(cudaGetLastError());
    return ret;
}
} // namespace q4
