// Device operations on canonical Fp and Fp[u]/(u*u-2).
// The host owns the public transcript. No challenge is sampled here.
#if defined(__clang__) && !defined(__CUDACC__)
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __forceinline__ inline __attribute__((always_inline))
__device__ __forceinline__ unsigned long long __umul64hi(unsigned long long a,unsigned long long b) {
    return (__uint128_t(a)*b)>>64;
}
#endif
using U=unsigned long long;
using I=long long;
using u=unsigned;
#define D __device__ __forceinline__
#define GPU extern "C" __global__
constexpr U P=U(0)-59;
constexpr u BLOCK=128;
D u tid(){u x;asm("mov.u32 %0, %%tid.x;":"=r"(x));return x;}
D u block(){u x;asm("mov.u32 %0, %%ctaid.x;":"=r"(x));return x;}
D u count(){u x;asm("mov.u32 %0, %%nctaid.x;":"=r"(x));return x;}
D u at(){return BLOCK*block()+tid();}
D void sync(){asm volatile("bar.sync 0;":::"memory");}
D U add(U a,U b){
    U s=a+b;
    return s<a||s>=P?s+59:s;
}
D U sub(U a,U b){return a-b-(a<b?59:0);}
D U red(U lo,U hi){
    U z=lo+59*hi;
    return add(z,59*(__umul64hi(59,hi)+U(z<lo)));
}
D U dot(U a,U b,U c,U d){
    U l=a*b, h=__umul64hi(a,b);
    U t=l+c*d, u=h+__umul64hi(c,d), v=u+(t<l);
    return add(red(t,v),(u<h||v<u)?3481:0);
}
struct alignas(16) E {U x,y;};
D E operator+(E a,E b){return {add(a.x,b.x),add(a.y,b.y)};}
D E operator-(E a,E b){return {sub(a.x,b.x),sub(a.y,b.y)};}
D E operator*(E a,E b){
    return {dot(a.x,b.x,add(a.y,a.y),b.y),dot(a.x,b.y,a.y,b.x)};
}
D E field(I a){return {a<0?P+U(a):U(a),0};}
D E line(E a,E b,E z){return a+z*(b-a);}
D U down(U v,u s){
    u a,b;
    asm volatile("shfl.sync.down.b32 %0,%1,%2,31,0xffffffff;":"=r"(a):"r"(u(v)),"r"(s));
    asm volatile("shfl.sync.down.b32 %0,%1,%2,31,0xffffffff;":"=r"(b):"r"(u(v>>32)),"r"(s));
    return U(a)|(U(b)<<32);
}
D E warp(E a){
    #pragma unroll
    for(u s=16;s;s>>=1)a=a+E{down(a.x,s),down(a.y,s)};
    return a;
}
template<int N> D void sum(E (&v)[N],E *out){
    __shared__ E rows[N][4];
    #pragma unroll
    for(int j=0;j<N;j++){
        E x=warp(v[j]);
        if((tid()&31)==0)rows[j][tid()/32]=x;
    }
    sync();
    if(tid()<32){
        #pragma unroll
        for(int j=0;j<N;j++){
            E x=warp(tid()<4?rows[j][tid()]:E{});
            if(tid()==0)out[N*block()+j]=x;
        }
    }
}
GPU void sum3(E *out,const E *x,u n){
    E a[3]{};
    for(u i=at();i<n;i+=BLOCK*count()){
        #pragma unroll
        for(int j=0;j<3;j++) a[j]=a[j]+x[3*i+j];
    }
    sum(a,out);
}

GPU void widen(double *y,const short *w,const unsigned char *shift,u n){
    u j=at();
    if(j<n)y[j]=double(I(w[j])*(I(1)<<shift[j%1024]));
}
GPU void split_in(double *a,const I *x,u n,u wide){
    u i=at();
    if(i>=n)return;
    a[i]=double(wide?x[i]>>22:x[i]);
    if(wide)a[i+n]=double(x[i]&((1<<22)-1));
}
GPU void combine_out(I *out,const double *a,u n,u wide){
    u i=at();
    if(i<n)out[i]=wide?I(a[i])*I(1<<22)+I(a[i+n]):I(a[i]);
}
GPU void range_leaves(E *out,const unsigned short *x,E a,E b,u n){
    u i=at();
    if(i<n){
        E w=field(x[i]);
        out[i]=a-w;
        out[i+n]=b-w;
    }
}
GPU void fraction_leaves(E *out,const E *x,E a,E b,E c,u n){
    u i=at();
    if(i<n){
        E v=x[2*i];
        out[2*i]=(c-v)*x[2*i+1];
        out[2*i+1]=(a-v)*(b-v);
    }
}
GPU void factors(E *out,const E *x,E c,E d,E tag,u n){
    u i=at();
    if(i<n){
        E v=x[2*i];
        out[2*i]=c-v;
        out[2*i+1]=x[2*i+1]+tag*(d-v);
    }
}
GPU void merge_tree(E *out,const E *x,u n,u frac){
    u i=at();
    if(i>=n)return;
    if(frac){
        E a=x[4*i],b=x[4*i+1],c=x[4*i+2],d=x[4*i+3];
        out[2*i]=a*d+b*c;
        out[2*i+1]=b*d;
    }else out[i]=x[2*i]*x[2*i+1];
}
template<u N> D E mix(const E *a,E tag){
    if constexpr(N==1)return a[0]*a[1];
    else return (a[0]+tag*a[1])*a[3]+a[1]*a[2];
}
template<u N> D void message(E *out,const E *x,const E *lo,const E *hi,u cut,u n,E tag){
    E v[3]{};
    for(u i=at();i<n;i+=BLOCK*count()){
        E w=lo[i&((1u<<cut)-1)]*hi[i>>cut];
        E a[2*N],b[2*N],d[2*N];
        #pragma unroll
        for(u j=0;j<2*N;j++){
            a[j]=x[4*N*i+j]; b[j]=x[4*N*i+j+2*N];
            d[j]=b[j]-a[j];
        }
        v[0]=v[0]+w*mix<N>(a,tag);
        v[1]=v[1]+w*mix<N>(b,tag);
        v[2]=v[2]+w*mix<N>(d,tag);
    }
    sum(v,out);
}
GPU void scalar_msg(E *o,const E *x,const E *lo,const E *hi,u cut,u n,E tag){
    message<1>(o,x,lo,hi,cut,n,tag);
}
GPU void ratio_msg(E *o,const E *x,const E *lo,const E *hi,u cut,u n,E tag){
    message<2>(o,x,lo,hi,cut,n,tag);
}
GPU void bind_pairs(E *o,const E *x,E r,u n,u width){
    u i=at();
    if(i<n){
        u k=i+(i&~(width-1u));
        o[i]=line(x[k],x[k+width],r);
    }
}

// Signed root opening. Packing is a dot over (position, residue)
// for every subring coordinate and every block. Each partial fits i128.
struct Acc {
    U lo,hi;
    D void push(U x,I y){
        U a=x*U(y);
        lo+=a;
        hi+=__umul64hi(x,U(y))-(y<0?x:0)+(lo<a);
    }
    D U value()const{
        U z=red(lo,hi);
        return hi>>63?sub(z,3481):z;
    }
};
GPU void root_pack(E *out,const short *data,const E *z,u d,u stride,u pos,u n){
    u id=at()/32;
    if(id>=n)return;
    u width=d/stride;
    u base=(id/width)*d*pos+(id%width)*stride;
    Acc a{},b{};
    for(u i=tid()%32;i<pos*stride;i+=32){
        I x=data[base+(i/stride)*d+i%stride];
        E y=z[i];
        a.push(y.x,x); b.push(y.y,x);
    }
    E v=warp({a.value(),b.value()});
    if(tid()%32==0)out[id]=v;
}
// A signed negacyclic shift is a positive read in (p,-p).
// Shard across sources, retaining i64 until the CPU checks i32 reach.
template<u N> D void shifts(I *out,const short *data,const u *offsets,u mass,u pos,u rows,u shards){
    __shared__ int w[2*N];
    u s=block()/pos,j=block()%pos;
    constexpr u T=(N+127)/128;
    I v[T]{};
    for(u r=s;r<rows;r+=shards){
        #pragma unroll
        for(u k=0;k<T;k++){
            u p=tid()+128*k;
            if(p<N){
                int x=data[(r*pos+j)*N+p]; w[p]=x; w[p+N]=-x;
            }
        }
        sync();
        for(u a=0;a<mass;a++){
            u i=offsets[r*mass+a]+tid();
            #pragma unroll
            for(u k=0;k<T;k++)v[k]+=w[(i+128*k)&(2*N-1)];
        }
        sync();
    }
    #pragma unroll
    for(u k=0;k<T;k++){
        u p=tid()+128*k;
        if(p<N)out[block()*N+p]=v[k];
    }
}
GPU void root_fold(I *out,const short *data,const u *offsets,u mass,u pos,u rows,u shards,u d){
    #define SHIFT(DIM) case DIM: shifts<DIM>(out,data,offsets,mass,pos,rows,shards); break
    switch(d){
        SHIFT(32);SHIFT(64);SHIFT(128);SHIFT(256);SHIFT(512);SHIFT(1024);SHIFT(2048);
    }
}
GPU void root_total(I *out,const I *x,u n,u shards){
    u i=at();
    if(i<n){
        I v=0;
        for(u j=0;j<shards;j++)v+=x[j*n+i];
        out[i]=v;
    }
}
