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
template<int C> Last batch(Program& p,E* data,int cols,int bits,bool send=true){
    Scope temp(p.a);
    int n=cols<<bits;
    E* buf=p.a.get<E>(size_t(n/2)*C);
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
G void gkr_round(E* out,const E* in,int n,const E* original,const E* point,int k){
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
        out[0]=a*v[0];out[1]=a*v[2]+b*(v[1]-v[0]-v[2]);out[2]=b*v[2];
    }
}
G void prepend(E* dst,const E* src,int n){
    int i=threadIdx.x;
    if(i<=n)dst[i]=src[i?i-1:n];
}
// Store a complete tree at its standard heap indices. After a level's
// claim is checked its ancestors are dead and can hold this level's folds.
template<int C> E* descend_layer(Program& p,E* heap,const E* point,int n,const E* tag,bool child){
    Scope tmp(p.a);
    auto v=heap+size_t(2*C)*(1<<n);
    auto r=p.coins+p.nc;
    int lo=n/2,hi=n-lo;
    E *eq=p.a.get<E>((2<<lo)+(2<<hi)),*upper=eq+(2<<lo);
    if(n)suffixes<<<blocks((2<<lo)+(2<<hi)),256,0,p.s>>>(eq,point,lo,hi);
    auto part=p.a.get<E>(3*32768);
    for(int j=0;j<n;j++){
        int m=1<<(n-j-1),grid=blocks(m);
        Suffix suffix=j+1<lo?Suffix{eq+(1<<(lo-j-1)),upper+(1<<hi),lo-j-1}:
                            Suffix{upper+m,nullptr,0};
        layer_message<C><<<grid,256,0,p.s>>>(part,v,m,tag,suffix);
        gkr_round<<<1,grid<32?32:256,0,p.s>>>(p.emit(3),part,grid,point,r,j);
        auto coin=p.draw();
        auto dst=v-size_t(2*C)*m;
        pairs<2*C><<<grid,256,0,p.s>>>(dst,v,m,coin);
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
G void word_leaves(E* out,const W* word,int n,const E* a,const E* b){
    for(int i=gid();i<n;i+=stride()){
        auto x=num(word[i]);
        out[i]=*a-x;out[i+n]=*b-x;
    }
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
    for(int i=0;i<1024/group;i++){
        Scope tmp(p.a);
        auto heap=p.a.get<E>(4*n);
        word_leaves<<<blocks(n),256,0,p.s>>>(heap+2*n,p.x.word+i*n,n,a,b);
        end[i]=descend<1>(p,heap,depth);
    }
    for(int i=0;i<1024/group;i++){
        auto tag=p.draw();
        word_times<<<blocks(h.n*group),256,0,p.s>>>(ret.time+i*h.n*group,end[i],tag,h,group,depth);
        expand_eq<<<4,256,0,p.s>>>(ret.channel+i*K,end[i],10,K);
    }
    GPU(cudaGetLastError());
    return ret;
}
} // namespace q3
