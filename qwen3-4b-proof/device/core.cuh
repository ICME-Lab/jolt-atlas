#pragma once
#include <climits>
#include <array>
#include "stack.cuh"
#include "duplex.cuh"
#include <cublas_v2.h>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <cmath>
#include <cstdint>
#include <limits>

namespace q4 {
using namespace akita_cuda;
using device::need;
using E = Ext;
using U = uint64_t;
using I = int64_t;
using B = uint8_t;
using W = uint16_t;
using S = int16_t;
using U32 = uint32_t;
using Z = __int128;
constexpr int K=512,T=1024,H=2560,F=9728,L=36,ST=73,V=151936,EMB=297,PAD=EMB*K;
constexpr int M=T*K,TILE=K*K,MD=1485,STRIP=385,A=1152,YH=1440;
constexpr int QKV=0,OM=60,GM=100,UM=195,DM=290;
constexpr int Y=730,ROT=1162,AUX=1522,HEAD=1882,ATT=1918,COARSE=1930,BANK=1935,EXT=1945,CNT=1946;
constexpr int REM=2048,LOW=2480,RHEAD=2840,RBANK=2849,WIDE=3069,OUT=3799,WORDS=4096;
constexpr int GAP=131072,EDGE=1<<19,BASE=65536,RAD=1<<20,UNIT=1<<22,MASS=4096;
constexpr int MAX_BYTES=96<<20,MAX_PUBLIC=64<<20,MAX_FIELDS=1<<19;
constexpr I HALF_WORD=9223372036854775779LL;
constexpr I EPS_FACTOR=4295;
constexpr E ONE{1,0},MARK{0,1};
constexpr unsigned FULL=0xffffffff;
static_assert(Y+36*12==ROT&&ROT+36*10==AUX&&CNT+68<=2048&&WIDE+730==OUT&&OUT+EMB==WORDS);
static_assert(WORDS*size_t(M)==size_t(1)<<31);
#define D __device__ __forceinline__
#define G __global__
D int gid(){return blockIdx.x*blockDim.x+threadIdx.x;}
D int stride(){return gridDim.x*blockDim.x;}
D int lane(){return threadIdx.x&31;}
inline int blocks(size_t n,int t=256){return int(std::min<size_t>(32768,(n+t-1)/t));}
inline int bits(int n){return 31-__builtin_clz(n);}
inline int ceil2(int n){return n<=1?1:2<<bits(n-1);}
D U mod(I x){return x<0?modulus+U(x):U(x);}
D void write_root_word(void* data,bool narrow,int i,int centered){
    if(narrow)static_cast<S*>(data)[i]=S(centered);
    else static_cast<U*>(data)[i]=mod(centered);
}
D E num(I x){return {mod(x),0};}
D E neg(E x){return E{}-x;}
D E times(E a,I k){U t=mod(k);return {reduce(wide(a.c0,t)),reduce(wide(a.c1,t))};}
D bool zero(E a){return !(a.c0|a.c1);}
D void addto(E& a,E b){a=a+b;}
D void bad(unsigned* err,unsigned why){atomicCAS(err,0u,why);}
D E reciprocal(E v,unsigned* err) {
    U d=sub(reduce(wide(v.c0,v.c0)),reduce(wide(add(v.c1,v.c1),v.c1)));
    if (!d) bad(err,13);
    U a=1;
    #pragma unroll 1
    for(U e=modulus-2;e;e>>=1){
        if(e&1) a=reduce(wide(a,d));
        d=reduce(wide(d,d));
    }
    return {reduce(wide(v.c0,a)),sub(0,reduce(wide(v.c1,a)))};
}
D E down(E x,unsigned d){return {__shfl_down_sync(FULL,x.c0,d),__shfl_down_sync(FULL,x.c1,d)};}
D I down(I x,unsigned d){return __shfl_down_sync(FULL,x,d);}
D Z down(Z x,unsigned d){
    U a=__shfl_down_sync(FULL,U(x),d), b=__shfl_down_sync(FULL,U(x>>64),d);
    return Z(I(b))*(Z(1)<<64)+Z(a);
}
template<class T> D T warp(T x){
    #pragma unroll
    for(int k=16;k;k>>=1) x=x+down(x,k);
    return x;
}
template<class T> D T all(T x){
    __shared__ T w[32];
    x=warp(x);
    __syncthreads();
    if(!lane()) w[threadIdx.x/32]=x;
    __syncthreads();
    if(threadIdx.x<32){
        T z=warp(threadIdx.x<blockDim.x/32?w[lane()]:T{});
        if(!threadIdx.x)w[0]=z;
    }
    __syncthreads();
    return w[0];
}
template<int C> D void sums(E (&v)[C],E* out){
    __shared__ E w[C][8];
    #pragma unroll
    for(int i=0;i<C;i++){
        E z=warp(v[i]);
        if(!lane())w[i][threadIdx.x/32]=z;
    }
    __syncthreads();
    if(threadIdx.x<32){
        #pragma unroll
        for(int i=0;i<C;i++){
            E z=warp(threadIdx.x<blockDim.x/32?w[i][threadIdx.x]:E{});
            if(!threadIdx.x)out[i]=z;
        }
    }
}
template<int C> G void sum_columns(E* out,const E* src,int n){
    E a[C]{};
    for(int i=threadIdx.x;i<n;i+=blockDim.x){
        #pragma unroll
        for(int j=0;j<C;j++)addto(a[j],src[C*i+j]);
    }
    sums(a,out);
}
D E chi(const E* p,int n,int i) {
    E v=ONE;
    for(int j=0;j<n;j++)v=v*((i>>j)&1 ? p[j]:ONE-p[j]);
    return v;
}
G void expand_eq(E* out,const E* p,int nb,int active){
    for(int i=gid();i<(1<<nb);i+=stride())out[i]=i<active?chi(p,nb,i):E{};
}
D void store32(B* a,unsigned v){
    #pragma unroll
    for(int j=0;j<4;j++)a[j]=B(v>>(j*8));
}
D void store64(B* a,U v){store32(a,unsigned(v));store32(a+4,unsigned(v>>32));}
D void store16(B* a,unsigned v){a[0]=B(v);a[1]=B(v>>8);}

// Only used while compiling the graph. Transient storage can be reused as
// soon as the final consumer is enqueued on the same stream.
struct Arena {
    B* base{};
    size_t pos{},peak{},capacity{};
    explicit Arena(size_t bytes):base(device::alloc<B>(bytes)),capacity(bytes){}
    template<class T> T* get(size_t n){
        T* p=reinterpret_cast<T*>(base+pos);
        pos+=(n*sizeof(T)+255)&~size_t(255);
        peak=std::max(pos,peak);
        if(pos>capacity)throw std::runtime_error("arena requested "+std::to_string(pos));
        return p;
    }
    ~Arena(){cudaFree(base);}
};
struct Scope {
    Arena& a; size_t old;
    explicit Scope(Arena& m):a(m),old(m.pos){}
    ~Scope(){a.pos=old;}
};


struct Shape {
    int t,r,keep;
    __host__ __device__ int first()const{return t-r;}
};
struct Edit {U32 pos; int delta;};
struct Run {int start,low,high;};
struct Constants {
    S gain[H];
    B exp[L][48];
    S head[L][2][128];
    S phase[2][T][64];
    S mass[GAP];
    W radius[PAD];
    Edit edits[54];
    Run label[4769];
};
static_assert(sizeof(Constants)==911356);
struct Model {
    const S* w;
    const Constants* c;
    const S* labels;
    const U* pin;
    D const S* layer(int l)const{return w+size_t(MD+STRIP*l)*TILE;}
    D int activation(int x)const{
        constexpr int cut=16<<18;
        return x < -cut?0:x>cut?(x+512)>>10:int(labels[x+cut]);
    }
};
struct Dir {
    I d,a,cross,improve;
    int c,k,bank,nj;
    unsigned norm;
    int edit[2];
    W j[64];
    int8_t v[64];
    D int delta(int col)const{
        int y=0;
        #pragma unroll
        for(int i=0;i<2;i++)if(abs(edit[i])==col+1)y+=edit[i]<0?-BASE:BASE;
        return y;
    }
    D int alpha()const{return k<=20?1:c*(1<<(k-20));}
    D int beta()const{return k>20?1:max(1,c);}
    D int cap()const{return k<=20?1<<k:BASE+((1<<(k-20))-1)*c;}
};
struct Head {I root,d;int stride,upper;};
struct Row {int shift,total,prev;};
struct Screen {I cut,error;int norm,step,e,count;};
struct Edge {int t,id;I score;};
struct Top {I score;int id,rounded;};
struct Trace {
    W* word_lo;
    W* word_hi;
    B* high;
    B* extra;
    Dir* dirs;
    Row* rows;
    int *gap,*gate,*up;
    Screen* screen;
    Top* top;
    Edge* edges;
    U32 *offset;
    static constexpr int size17=A*M/2+A*M/32+A*(T/2);
    D int slot(int b,int t,int k)const{
        return b*M+(t>=T/2?t-T/2:T/2-1-t)*T+(t>=T/2?k:T-1-k);
    }
    D int read_gap(int b,int t,int k)const{
        if(t<T/2&&k==t)return gap[A*M/2+A*M/32+b*(T/2)+t];
        int i=slot(b,t,k);
        unsigned hi=reinterpret_cast<const U32*>(gap+A*M/2)[i>>5];
        return reinterpret_cast<const W*>(gap)[i]+int((hi>>(i&31))&1)*65536;
    }
    D void put_gap(int b,int t,int k,int g)const{
        bool diag=t<T/2&&k==t,live=k<=t&&!diag;
        if(diag)gap[A*M/2+A*M/32+b*(T/2)+t]=g;
        int i=slot(b,t,k);
        if(live)reinterpret_cast<W*>(gap)[i]=W(g);
        // Reflected warps are reversed. Only the two complementary
        // boundary warps share a high word. It starts at zero.
        unsigned mask=__ballot_sync(FULL,live&&g>=65536);
        if(!lane()&&mask)atomicOr(reinterpret_cast<U32*>(gap+A*M/2)+(i>>5),t>=T/2?mask:__brev(mask));
    }
    D void set(int p,int i,W v)const{
        size_t off=size_t(p)*M+i;
        if(off<(size_t(1)<<30))word_lo[off]=W(v^0x8000u);
        else word_hi[off-(size_t(1)<<30)]=v;
    }
    D int ordinary(int p,int i)const{
        size_t off=size_t(p)*M+i;
        return off<(size_t(1)<<30)?int(W(word_lo[off]^0x8000u)):int(word_hi[off-(size_t(1)<<30)]);
    }
    D int read(int p,int i)const{return ordinary(p,i)-32768;}
    D int height(int s,int i)const{
        return read(5*s,i)+dirs[s*T+i%M/K].delta((i/M)*K+i%K);
    }
    D int wide(int p,int i)const{return ordinary(p,i)+(int(high[(p-WIDE)*M+i])<<16);}
    D void set_wide(int p,int i,int x)const{set(p,i,W(x));high[(p-WIDE)*M+i]=B(x>>16);}
};
D int idx(int t,int col){return col/K*M+t*K+col%K;}
D int tile(int row,int col){return (row/K*5+col/K)*TILE+row%K*K+col%K;}
inline Trace allocate(Arena& a,W* lower=nullptr){
    return {lower?lower:a.get<W>(size_t(1)<<30),a.get<W>(size_t(1)<<30),
            a.get<B>((WORDS-WIDE)*M),a.get<B>(365*M),
            a.get<Dir>(ST*T),a.get<Row>(A*T),a.get<int>(Trace::size17),a.get<int>(L*F*T),
            a.get<int>(L*F*T),a.get<Screen>(T),a.get<Top>(T*20),a.get<Edge>(EDGE),
            a.get<U32>(T+1)};
}
struct Mail{
    unsigned err,bytes,public_len,first,vectors;
    U seed[4];
};
struct Program{
    Shape h;
    Model model;
    Trace x;
    cudaStream_t s;
    Arena& a;
    const unsigned* request;
    Mail* mail;
    B* head;
    E* fields;
    E* coins;
    int nf{},nc{},absorbed{};
    bool started{},low_vram{};
    const E* zk_pads{};
    E* zk_masked{};
    int zk_pad_cursor{};
    int zk_unmasked_begin{-1};
    int zk_unmasked_end{-1};
    E* emit(int n=1){
        E* v=fields+nf;nf+=n;need(nf<=MAX_FIELDS,"too many fields");return v;
    }
    E* grab(int n=1){
        E* v=coins+nc;nc+=n;need(nc<12*1024*1024,"too many coins");return v;
    }
    E* draw(int n=1);
    E* eq(const E* p,int nb,int active=INT_MAX){
        E* q=a.get<E>(1<<nb);
        expand_eq<<<blocks(1<<nb),256,0,s>>>(q,p,nb,active);
        return q;
    }
    template<int C> void total(E* out,const E* src,int n){
        sum_columns<C><<<1,256,0,s>>>(out,src,n);
    }
};
} // namespace q4
