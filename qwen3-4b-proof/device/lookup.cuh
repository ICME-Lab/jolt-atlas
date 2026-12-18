#pragma once
#include "screen.cuh"

namespace q4 {
constexpr int NF=L*19,NO=L*8,BITS=18;
D int ff_tile(int b){return MD+STRIP*(b/19)+5*(b%19);}
D int out_tile(int b){return MD+STRIP*(b/8)+OM+5*(b%8);}
// One warp evaluates a row of five adjacent physical tiles. The two
// signed components of the correction get the same projection as the row.
D E project(Model m,int tile,int row,const E* c,bool repair=false){
    E v{};
    for(int b=0;b<5;b++){
        auto w=m.w+size_t(tile+b)*TILE+row*K;
        #pragma unroll 4
        for(int j=lane();j<K;j+=32)addto(v,times(c[b*K+j],w[j]));
    }
    if(repair&&tile>=MD+34*STRIP){
        for(int i=lane();i<54;i+=32){
            auto e=m.c->edits[i];
            int b=int(e.pos/TILE)-tile;
            if(b>=0&&b<5&&e.pos/K%K==unsigned(row))addto(v,times(c[b*K+e.pos%K],e.delta));
        }
    }
    return warp(v);
}
struct Test{
    Prefix prefix;
    Keys keys;
    E *masses,*down,*values,*z;
    D E ff(int b,int t)const{return prefix.time[t]*prefix.suffix[b/19*2+2];}
    D E att(int head,int t)const{return times(prefix.time[t]*prefix.suffix[head/32*2+1],64);}
    D E* tags(int head,int t)const{return masses+2*(t*A+head);}
    D E gate(Trace x,int b,int t,int col)const{
        E w=times(down[b*K+col],x.up[b*M+t*K+col]);
        return ONE+*z*ff(b,t)*w;
    }
    D E gap(int head,int t,int k)const{
        auto q=tags(head,t);
        return ONE+*z*(att(head,t)*(values[head*T+k]-values[head*T+t])+q[0]+*z*q[1]);
    }
    D E key(int i)const{return i<GAP?MARK+num(i):num(keys.gate(i));}
    D E label(Model m,int i)const{
        return i<GAP?num(mass(m.c,i-1))+times(*z,m.c->mass[i]):times(*z,m.activation(keys.gate(i)));
    }
};
inline Test make_test(Program& p,Prefix prefix,Keys keys){
    return {prefix,keys,factored(p,T,2*A),p.a.get<E>((NF+NO)*K),p.a.get<E>(A*T),nullptr};
}
G void down_rows(Model m,Test a){
    for(int i=gid()/32;i<(NF+NO)*K;i+=stride()/32){
        int b=i/K;
        int tile=b<NF?ff_tile(b)+DM:out_tile(b-NF);
        E v=project(m,tile,i%K,a.prefix.channel);
        if(!lane())a.down[i]=v;
    }
}
D int value_at(Trace x,const Constants* c,int b,int t,int j){
    int l=b/32,h=b%32/4;
    return x.read(Y+l*12+10,idx(t,h*128+j))*(1<<c->exp[l][40+h]);
}
G void out_values(Trace x,const Constants* c,Test a){
    for(int i=gid()/32;i<A*T;i+=stride()/32){
        int b=i/T,t=i%T;E v{};
        auto w=a.down+NF*K+b*128;
        #pragma unroll
        for(int j=lane();j<128;j+=32)addto(v,times(w[j],value_at(x,c,b,t,j)));
        v=warp(v);
        if(!lane())a.values[i]=v;
    }
}
G void ff_other(E* out,Trace x,Model m){
    I v=0;
    for(int i=gid();i<NF*M;i+=stride())v+=m.activation(x.gate[i]);
    v=all(v);
    if(!threadIdx.x){
        auto w=out+3*blockIdx.x;
        w[0]={};w[1]=num(v);w[2]={};
    }
}
G void att_other(E* out,Trace x,const Constants* c,Test a){
    E y[3]{};
    for(int i=gid();i<A*T*T;i+=stride()){
        int k=i%T,t=i/T%T,b=i/(T*T);
        if(k>t)continue;
        int n=mass(c,x.gap[i]-1);
        if(n)addto(y[1],times(a.att(b,t)*(a.values[b*T+k]-a.values[b*T+t]),n));
        if(!k){
            auto r=x.rows[b*T+t];auto tags=a.tags(b,t);
            addto(y[0],num(r.prev));addto(y[1],num(r.total)+times(tags[0],r.prev));
            addto(y[2],times(tags[1],r.total));
        }
    }
    sums(y,out+3*blockIdx.x);
}
inline void other(Program& p,Test& a){
    Scope tmp(p.a);
    auto s=p.s;
    down_rows<<<4096,256,0,s>>>(p.model,a);
    out_values<<<4096,256,0,s>>>(p.x,p.model.c,a);
    auto part=p.a.get<E>(3*65536);
    ff_other<<<32768,256,0,s>>>(part,p.x,p.model);
    att_other<<<32768,256,0,s>>>(part+3*32768,p.x,p.model.c,a);
    p.total<3>(p.emit(3),part,65536);
    a.z=p.draw();
}
G void ff_hist(Trace x,Test a,Bins bin){
    for(int i=gid();i<NF*M;i+=stride()){
        int b=i/M,t=i%M/K;
        bin.put(a.keys.index(x.gate[i]),a.gate(x,b,t,i%K));
    }
}
G void att_hist(Trace x,Test a,Bins bin){
    for(int i=gid();i<A*T*T;i+=stride()){
        int k=i%T,t=i/T%T,b=i/T/T;
        if(k<=t)bin.put(x.gap[i],a.gap(b,t,k));
    }
}
G void pack_hist(Test a,Model m,Bins bin,E* hist,S* raw,E* sums_out){
    E total{};
    for(int i=gid();i<CELLS;i+=stride()){
        E v=bin.at(i);hist[i]=v;
        addto(total,v*a.label(m,i));
        int start=(i/DICT)*8*DICT+i%DICT;
        #pragma unroll
        for(int j=0;j<8;j++)
            raw[start+j*DICT]=S(int(W((j<4?v.c0:v.c1)>>(16*(j%4))))-32768);
    }
    total=all(total);
    if(!threadIdx.x)sums_out[blockIdx.x]=total;
}
inline E* bind_table(Program& p,Test a,const device::Stack& late,bool single){
    auto hist=p.a.get<E>(CELLS);
    Scope tmp(p.a);
    auto s=p.s;
    auto bin=empty(p,CELLS,single);
    ff_hist<<<32768,256,0,s>>>(p.x,a,bin);
    att_hist<<<32768,256,0,s>>>(p.x,a,bin);
    auto sums_out=p.a.get<E>(32768);
    pack_hist<<<32768,256,0,s>>>(a,p.model,bin,hist,static_cast<S*>(late.source),sums_out);
    late.commit(s);
    copy(p,p.emit(16),reinterpret_cast<const E*>(late.image.public_payload),16);
    p.total<1>(p.emit(),sums_out,32768);
    return hist;
}

enum Kind{Gate,Triangle,Diagonal};
struct Piece {
    Kind kind;
    int start,used,step,n,offset;
    const E *point{},*g{},*w{};
    D void slot(int i,int& b,int& t,int& k)const{
        b=start+i/step;i%=step;
        if(kind==Gate){t=i/K;k=i%K;}
        else if(kind==Diagonal){t=k=i;}
        else{
            t=i/T+T/2;k=i%T;
            if(k>t){t=T-1-t;k=T-1-k;}
        }
    }
};
inline std::array<Piece,7> pieces(){
    return {Piece{Gate,0,512,M,512*M,0},Piece{Gate,512,172,M,512*M,0},
            Piece{Triangle,0,340,M,512*M,172*M},Piece{Triangle,340,512,M,512*M,0},
            Piece{Triangle,852,256,M,256*M,0},Piece{Triangle,1108,44,M,64*M,0},
            Piece{Diagonal,0,A,T/2,64*M,44*M}};
}
struct Column {
    int high{},start{};
    const E *r{},*alpha{},*unit{},*point{},*g{},*rho{};
};
G void column_tags(E* a,const E* values,const E* r,Mail* mail){
    int i=threadIdx.x;
    E v{};
    #pragma unroll
    for(int j=1;j>=0;j--){
        E y{};
        #pragma unroll
        for(int k=3;k>=0;k--)y=times(y,65536)+values[8*i+4*j+k]+num(32768);
        v=MARK*v+y;
    }
    a[i]=neg(v);
    if(!i){
        E theta=chi(r,BITS,DICT-1);
        a[DB]=zero(theta)?E{}:ONE;
        a[DB+1]=zero(theta)?ONE:reciprocal(theta,&mail->err);
    }
}
G void dictionary_sites(E* sites,Test a,Column col,const E* eq){
    for(int i=gid();i<CELLS;i+=stride()){
        sites[2*i]=a.key(i);
        sites[2*i+1]=col.alpha[i/DICT]*col.unit[1]*eq[i%DICT];
    }
}
G void weight_tag(E* v,const E* w,const E* unit){*v=zero(*unit)?E{}:*w;}
G void occurrences(Trace x,Test a,Piece piece,E* sites,const E* unit){
    for(int i=gid();i<piece.used*piece.step;i+=stride()){
        E key{},v{};int b,t,k;
        piece.slot(i,b,t,k);
        if(piece.kind==Gate){key=num(x.gate[b*M+t*K+k]);v=a.gate(x,b,t,k);}
        else{key=MARK+num(x.gap[(b*T+t)*T+k]);v=a.gap(b,t,k);}
        sites[2*i]=key;sites[2*i+1]=zero(*unit)?E{}:v;
    }
}
G void fractions(E* out,int n,const E* sites,Poles z){
    E c=z.c();
    for(int i=gid();i<n;i+=stride()){
        E k=sites[2*i],w=sites[2*i+1];
        out[2*i]=(c-k)*w;
        out[2*i+1]=(*z.a-k)*(*z.b-k);
    }
}
inline void fraction(Program& p,Test a,Piece* first,Piece* finish,Poles z,Column& col,bool last){
    Scope tmp(p.a);
    int n=first->n,depth=bits(n),end=0;
    auto sites=p.a.get<E>(2*n),heap=p.a.get<E>(4*n);
    for(auto m=first;m<finish;m++){
        int len=m->step*m->used;
        need(m->n==n&&m->offset==end,"mixed offset");
        occurrences<<<blocks(len),256,0,p.s>>>(p.x,a,*m,sites+2*end,col.unit);
        end+=len;
    }
    need(end<=n,"mixed sites");
    if(end<n)GPU(cudaMemsetAsync(sites+2*end,0,2*size_t(n-end)*sizeof(E),p.s));
    if(last){
        col.start=(end+DICT-1)/DICT;
        col.high=depth-BITS;
        need((col.start+DB)*DICT<=n,"joined capacity");
        auto weights=p.eq(col.r,BITS);
        dictionary_sites<<<blocks(CELLS),256,0,p.s>>>(sites+2*col.start*DICT,a,col,weights);
    }
    fractions<<<blocks(n),256,0,p.s>>>(heap+2*n,n,sites,z);
    auto r=descend<2>(p,heap,depth);
    auto tag=p.draw();
    auto x=descend_layer<1>(p,heap,r,depth,tag,false,sites,z);
    for(auto m=first;m<finish;m++)m->point=x;
    if(last)col.point=x;
}
G void table_pairs(E* v,Model m,Test a,const E* hist,Poles z,const E* eta,Mail* mail){
    for(int i=gid();i<CELLS;i+=stride()){
        E key=a.key(i);
        auto den=(*z.a-key)*(*z.b-key);
        v[2*i]=hist[i];v[2*i+1]=a.label(m,i)+*eta*(z.c()-key)*reciprocal(den,&mail->err);
    }
}
G void signed_values(E* y,const void* data,bool narrow,const E* eq,int n,int groups){
    int b=blockIdx.x/groups,i=blockIdx.x%groups;
    E s{};
    for(int j=i*blockDim.x+threadIdx.x;j<n;j+=blockDim.x*groups){
        int k=b*n+j;
        if(narrow)addto(s,times(eq[j],static_cast<const S*>(data)[k]));
        else{
            U v=static_cast<const U*>(data)[k];
            addto(s,times(eq[j],v>modulus/2?I(v-modulus):I(v)));
        }
    }
    s=all(s);
    if(!threadIdx.x)y[blockIdx.x]=s;
}
G void reduce_values(E* y,const E* src,int n){
    E v{};
    for(int i=threadIdx.x;i<n;i+=blockDim.x)addto(v,src[blockIdx.x*n+i]);
    v=all(v);
    if(!threadIdx.x)y[blockIdx.x]=v;
}
inline void signed_eval(Program& p,const void* data,int cols,int depth,const E* point,E* out){
    Scope tmp(p.a);
    int groups=128;
    auto weights=p.eq(point,depth);
    auto partial=p.a.get<E>(cols*groups);
    signed_values<<<cols*groups,256,0,p.s>>>(partial,data,true,weights,1<<depth,groups);
    reduce_values<<<cols,256,0,p.s>>>(out,partial,groups);
}
inline Query dictionary_end(Program& p,Test a,const E* d,Poles z,const device::Stack& late,Column& col){
    Scope tmp(p.a);
    auto pairs=p.a.get<E>(2*CELLS);
    auto eta=p.draw();
    table_pairs<<<blocks(CELLS),256,0,p.s>>>(pairs,p.model,a,d,z,eta,p.mail);
    auto last=batch<2>(p,pairs,DB,BITS,false);
    auto y=p.emit(8*DB);
    signed_eval(p,late.source,8*DB,BITS,last.point,y);
    auto alpha=p.grab(DB+2);
    column_tags<<<1,32,0,p.s>>>(alpha,y,last.point,p.mail);
    col.r=last.point;col.alpha=alpha;col.unit=alpha+DB;
    return {last.point,y};
}

struct Coeff {
    E *gate_time,*gate_beta;
    E *key,*query,*diag,*wq,*wd;
    E *value,*shift,*eta;
    Column column{};
    D E* time(int b)const{return gate_time+b*T;}
};
G void gate_coeff(Test a,Piece p,Coeff o,int dim){
    for(int i=gid();i<p.used*K;i+=stride()){
        int b=p.start+i/K,j=i%K;
        E s=chi(p.point+19,dim,p.offset/p.step+i/K);
        E v=s*chi(p.point,9,j);
        o.gate_beta[2*b*K+j]=*p.g*v;
        o.gate_beta[(2*b+1)*K+j]=*p.w*v*(*a.z);
        for(int t=j;t<T;t+=K){
            E u=chi(p.point+9,10,t);
            o.time(2*b)[t]=u;
            o.time(2*b+1)[t]=u*a.ff(b,t);
        }
    }
}
G void triangle_coeff(Piece p,Coeff o,int dim){
    for(int i=gid();i<p.used*T;i+=stride()){
        int q=T/2,t=i%T,b=p.start+i/T,k=t<q?q-1-t:t-q;
        int j=b*T+t;
        E s=chi(p.point+2*10-1,dim,p.offset/p.step+i/T);
        E m=s*chi(p.point+10,10-1,k);
        o.key[j]=chi(p.point,10,t);
        o.query[j]=neg(*p.g*m);
        o.wq[j]=*p.w*m;
    }
}
G void diagonal_coeff(Piece p,Coeff o,int dim){
    for(int i=gid();i<p.used*T;i+=stride()){
        int t=i%T,b=p.start+i/T;
        int j=b*T+t;
        E s=chi(p.point+10-1,dim,p.offset/p.step+i/T);
        E m=t<T/2?s*chi(p.point,10-1,t):E{};
        o.diag[j]=neg(*p.g*m);
        o.wd[j]=*p.w*m;
    }
}
G void discharge(Test a,Coeff o,const E* eta){
    int head=gid();
    if(head>=A)return;
    E k=*eta*(*a.z)*(*a.z);
    if(!head)*o.eta=k;
    int i=head*T;
    E hi{},lo{},prefix=ONE,reverse{};
    for(int t=T-1;t>=0;t--){
        E u=a.att(head,t),s=u*o.wq[i+t],tail;
        if(t>=T/2){
            addto(hi,s);
            tail=hi*o.key[i+t];
        }else{
            tail=hi*o.key[i+t]+lo*o.key[i+T-1-t]+u*o.wd[i+t];
            addto(lo,s);
        }
        // Query and diag already include the negation for causal products.
        E key=o.query[i+t],w=o.wq[i+t];
        if(t>=T/2){
            key=key*prefix;w=w*prefix;
            prefix=prefix-o.key[i+t];
            addto(reverse,o.key[i+t]);
        }else{
            reverse=reverse-o.key[i+T-1-t];
            key=key*reverse+o.diag[i+t];w=w*reverse+o.wd[i+t];
        }
        o.shift[i+t]=neg(key);
        o.value[i+t]=*a.z*(tail-u*w)-times(k*u,MASS);
    }
}
inline Coeff lookup(Program& p,Test& a,const device::Stack& late,bool single,Query& query){
    auto s=p.s;
    auto v=pieces(); Column col{};
    other(p,a);
    {
        Scope tmp(p.a);
        auto table=bind_table(p,a,late,single);
        Poles poles{p.draw(),p.draw(),p.draw()};
        query=dictionary_end(p,a,table,poles,late,col);
        for(size_t i=0,j;i<v.size();i=j){
            j=i+1;
            while(j<v.size()&&v[j].offset)j++;
            fraction(p,a,v.data()+i,v.data()+j,poles,col,j==v.size());
        }
    }
    auto g=[&](){return p.a.get<E>(A*T);};
    Coeff o{p.a.get<E>(2*NF*T),p.a.get<E>(2*NF*K),g(),g(),g(),g(),g(),g(),g(),p.a.get<E>(1)};
    E *gTag{},*wTag{};
    for(auto& t:v){
        if(!t.offset){
            gTag=p.draw();auto raw=p.draw();wTag=p.grab();
            weight_tag<<<1,1,0,s>>>(wTag,raw,col.unit);
        }
        t.g=gTag;t.w=wTag;
        int d=bits(t.n/t.step);
        if(t.kind==Gate)gate_coeff<<<blocks(t.used*K),256,0,s>>>(a,t,o,d);
        if(t.kind==Triangle)triangle_coeff<<<blocks(t.used*T),256,0,s>>>(t,o,d);
        if(t.kind==Diagonal)diagonal_coeff<<<blocks(t.used*T),256,0,s>>>(t,o,d);
    }
    col.g=gTag;col.rho=p.draw();o.column=col;
    auto eta=p.draw();
    discharge<<<blocks(A),256,0,s>>>(a,o,eta);
    GPU(cudaGetLastError());
    return o;
}
} // namespace q4
