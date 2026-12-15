// I0198. A CTA consumes 8192 words. In the first pass each integer
// statistic is weighted on the low axes, then on the common high axes.
// No new challenge is used in a grid pass.
#if defined(__clang__) && defined(__CUDA__) && !defined(__CUDACC__)
#define __CUDACC__
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __forceinline__ inline __attribute__((always_inline))
__device__ __forceinline__ unsigned long long __umul64hi(unsigned long long a, unsigned long long b) {
    return (__uint128_t(a)*b) >> 64;
}
#endif
#include "fp64.cuh"
using namespace akita_cuda;
using E = Ext;
using U = uint64_t;
using I = long long;
using u = unsigned;
struct alignas(16) Four { u w[4]; };
struct Pair { E a,b; };

// Each tile contains eight packed pairs, each CTA contains 512 tiles.
AKITA_HD u indexPair(u cta,u tile,u lane) {
    return (512*cta+tile)*8+(lane&7);
}

// F1286–F1288. Keep the signed product in two's complement. Each
// coordinate stays strictly below 2^127 in magnitude before reduction.
struct Acc {
    U lo,hi;
    AKITA_HD void push(U a,I b) {
        const Wide v = wide(a,U(b));
        lo += v.lo;
        hi += v.hi - (b<0 ? a:0) + (lo<v.lo);
    }
    AKITA_HD U end() const {
        U x=reduce({lo,hi});
        return hi>>63 ? sub(x,59*59):x;
    }
};
struct Both {
    Acc a,b;
    AKITA_HD void push(E w,I x) { a.push(w.c0,x); b.push(w.c1,x); }
    AKITA_HD E end() const { return {a.end(),b.end()}; }
};
AKITA_HD int left(u w) { return int(w & 65535); }
AKITA_HD int right(u w) { return int(w >> 16); }
AKITA_HD I mul(int a,int b) { return I(a)*b; }

// Nine entries of F0834 or the unshifted face of F1280.
// The 4x2 table has a fastest pair bit within a four-pair face.
AKITA_HD void face(const int x[8], I m[9], bool raw) {
    const int a=x[0], b=x[1], c=x[2], d=x[3], e=x[4], f=x[5], g=x[6], h=x[7];
    const I fast0=mul(c-a,d-b), fast1=mul(g-e,h-f);
    if (raw) {
        m[0]=mul(a,b); m[1]=mul(c,d); m[2]=mul(e,f); m[3]=mul(g,h);
        m[4]=fast0; m[5]=fast1;
    } else {
        m[0]=fast0; m[1]=fast1;
        m[2]=mul(e,f)-mul(a,b); m[3]=e+f-a-b;
        m[4]=mul(g,h)-mul(c,d); m[5]=g+h-c-d;
    }
    m[6]=mul(e-a,f-b); m[7]=mul(g-c,h-d);
    m[8]=mul(g-e-c+a,h-f-d+b);
}
AKITA_HD void quad(const Four &p,const Four &other,u side,I m[9]) {
    int x[8];
#pragma unroll
    for (u j=0;j<4;++j) {
        const int a=left(p.w[j]), b=right(p.w[j]);
        x[2*j]=side==2 ? left(other.w[j])-a:a;
        x[2*j+1]=side==2 ? right(other.w[j])-b:b;
    }
    face(x,m,side==2);
    if (side==3) {
#pragma unroll
        for (u j=0;j<2;++j) {
            int a=left(p.w[j]), b=right(p.w[j]), c=left(other.w[j]), d=right(other.w[j]);
            m[2*j]=mul(a,b)-mul(c,d);
            m[2*j+1]=a+b-c-d;
        }
    }
}
AKITA_HD Pair dotFour(Four v,const E *w,E z) {
    Both a{},b{};
#pragma unroll
    for (u j=0;j<4;++j) {
        a.push(w[j],left(v.w[j]));
        b.push(w[j],right(v.w[j]));
    }
    return {z-a.end(),z-b.end()};
}

#ifndef HOST_TEST
#define GPU extern "C" __global__
#define D __device__ __forceinline__
D u tid() { u t; asm("mov.u32 %0, %%tid.x;":"=r"(t)); return t; }
D u group() { u t; asm("mov.u32 %0, %%ctaid.x;":"=r"(t)); return t; }
D void sync() { asm volatile("bar.sync 0;":::"memory"); }
D u at(u x,u lane) {
    u y;
    asm volatile("shfl.sync.idx.b32 %0,%1,%2,31,0xffffffff;":"=r"(y):"r"(x),"r"(lane));
    return y;
}
D U down(U x,u stride) {
    u a,b;
    asm volatile("shfl.sync.down.b32 %0,%1,%2,31,0xffffffff;":"=r"(a):"r"(u(x)),"r"(stride));
    asm volatile("shfl.sync.down.b32 %0,%1,%2,31,0xffffffff;":"=r"(b):"r"(u(x>>32)),"r"(stride));
    return (U(b)<<32)|a;
}
template <u Step> D E sum(E x) {
#pragma unroll
    for(u s=16;s>=Step;s/=2) x=x+E{down(x.c0,s),down(x.c1,s)};
    return x;
}

// The 31 outputs occupy lanes 0..30. Lanes 0..7 first hold the
// corners, 8..11 form their high differences, 12..23 form edges
// of the three faces and 24..26 their mixed differences.
D I butterflies(u lane,u p) {
    int x=left(p),y=right(p);
    u q=at(p,(lane&3)+4);
    if (lane>=8 && lane<12) { x=left(q)-x; y=right(q)-y; }
    u i=(lane-12)&3, j=(lane-12)&12;
    u lo=(j+((i&1)<<(i<2)))&31;
    u hi=(lo+(i<2?1:2))&31;
    int a=int(at(u(x),hi))-int(at(u(x),lo));
    int b=int(at(u(y),hi))-int(at(u(y),lo));
    if (lane>=12 && lane<24) { x=a;y=b; }
    lo=12+4*(lane&3);
    a=int(at(u(x),lo+1))-int(at(u(x),lo));
    b=int(at(u(y),lo+1))-int(at(u(y),lo));
    if (lane>=24 && lane<27) { x=a; y=b; }
    // Six differences of (product,sum). Keep the products at
    // lanes 2..7. The matching sums use lanes 0,1,27..30.
    u target=(lane<2 ? lane+2:lane>=27 ? lane-23:lane)&7;
    u ref=target-(target>=4 && target<6 ? 4:2);
    u old=at(p,ref&7), now=at(p,target);
    if (lane<2 || lane>=27) return left(now)+right(now)-left(old)-right(old);
    return mul(x,y) - (lane<8 ? mul(left(old),right(old)):0);
}

template <u Shape> D void grid(const Four *words,const E *weight,E *out) {
    const u t=tid(),lane=t&31,warp=t>>5,cta=group();
    constexpr u length=Shape==2 ? 1024:512;
    constexpr u step=Shape==2 ? 1:4;
    constexpr u cols=Shape==2 ? 9:31;
    __shared__ E scratch[4*32];
    if constexpr (Shape==31) {
        Both v{};
#pragma unroll 1
        for (u k=warp;k<length;k+=4) {
            u pos=indexPair(cta,k,lane);
            u p=words[pos/4].w[pos&3];
            v.push(weight[k],butterflies(lane,p));
        }
        scratch[32*warp+lane]=v.end();
    } else {
        Both x[9]={};
#pragma unroll 1
        for (u k=t/step;k<length;k+=128/step) {
            Four p=words[1024*cta+(Shape==2?k:2*k+(lane&1))],other{};
            if constexpr (Shape!=2) {
#pragma unroll
                for(u r=0;r<4;++r) other.w[r]=at(p.w[r],lane^1);
            }
            I m[9];
            quad(p,other,lane&(step-1),m);
            E w=weight[k];
#pragma unroll
            for(u r=0;r<9;++r) x[r].push(w,m[r]);
        }
#pragma unroll
        for(u r=0;r<9;++r) {
            E v=sum<step>(x[r].end());
            u col=9*lane+r;
            if (lane<step && col<cols) scratch[32*warp+col]=v;
        }
    }
    sync();
    if (t<cols) out[cols*cta+t]=(scratch[t]+scratch[32+t])+(scratch[64+t]+scratch[96+t]);
}
GPU void two(const Four *p,const E *w,E *o){ grid<2>(p,w,o); }
GPU void four(const Four *p,const E *w,E *o){ grid<4>(p,w,o); }
GPU void warp(const Four *p,const E *w,E *o){ grid<31>(p,w,o); }

// A single CTA per high-address segment and statistic. Each partial
// sum enters exactly once. No host-side summation over the witness.
GPU void total(const E *partial,const E *hi,E *out,u width,u per) {
    u t=tid(),j=group(),off=(j/width)*per;
    E v{};
    for(u k=off+t;k<off+per;k+=128) v=v+partial[k*width+j%width]*hi[k];
    v=sum<1>(v);
    __shared__ E buf[4];
    if ((t&31)==0) buf[t/32]=v;
    sync();
    if (!t) out[j]=(buf[0]+buf[1])+(buf[2]+buf[3]);
}

// The fused reference computes one endpoint and the curvature.
// The other endpoint follows from the claim, even at a Boolean point.
template<bool Keep> D void next(const Four *p,const E *cfg,const E *w,E *parts,E *v,u shift,u choose) {
    u t=tid(),b=group();
    E z=cfg[5+(b>>shift)];
    E a{},k{};
#pragma unroll 1
    for (u i=t;i<512;i+=128) {
        u j=b*1024+2*i;
        Pair l=dotFour(p[j],cfg,z),r=dotFour(p[j+1],cfg,z);
        if constexpr (Keep) {
            // Four contiguous planes per CTA. Each warp writes 32
            // adjacent 16-byte elements per instruction.
            u q=b*2048+i;
            v[q]=l.a; v[q+512]=l.b; v[q+1024]=r.a; v[q+1536]=r.b;
        }
        E u0=w[i];
        a=a+u0*(choose?r.a*r.b:l.a*l.b);
        k=k+u0*((r.a-l.a)*(r.b-l.b));
    }
    a=sum<1>(a);
    k=sum<1>(k);
    __shared__ E s[8];
    if ((t&31)==0) { s[t/32]=a; s[4+t/32]=k; }
    sync();
    if(t<2) { u j=t*4; parts[2*b+t]=(s[j]+s[j+1])+(s[j+2]+s[j+3]); }
}
GPU void keep(const Four *p,const E *c,const E *w,E *a,E *v,u s,u b) { next<true>(p,c,w,a,v,s,b); }
GPU void replay(const Four *p,const E *c,const E *w,E *a,E *v,u s,u b) { next<false>(p,c,w,a,v,s,b); }
D Pair line(Pair l,Pair r,E x) {return {fold(l.a,r.a,x),fold(l.b,r.b,x)};}
D void save(E *out,u k,Pair value) {
    u j=(k/512)*1024+(k%512);
    out[j]=value.a; out[j+512]=value.b;
}
GPU void last(const E *v,const E *cfg,E *out) {
    u k=group()*128+tid(), q=(k/512)*2048+(k%512);
    save(out,k,line({v[q],v[q+512]},{v[q+1024],v[q+1536]},cfg[4]));
}
GPU void restore(const Four *p,const E *cfg,E *out,u shift) {
    u k=group()*128+tid();
    E z=cfg[5+((k/512)>>shift)];
    save(out,k,line(dotFour(p[2*k],cfg,z),dotFour(p[2*k+1],cfg,z),cfg[4]));
}

// Independent deterministic input and bitwise device check. Untimed.
D u data(u k,u salt) {
    if (salt==0) return 0xffffffffu;
    if (salt==1) return (k&4) ? ((k&2)?0xffffffffu:0) : ((k&1)?0xffff0000u:65535);
    u x=k^salt;
    x=(x^(x>>16))*0x7feb352du; x=(x^(x>>15))*0x846ca68bu;
    return x^(x>>16);
}
GPU void generate(u *v,u salt) {u i=group()*128+tid();v[i]=data(i,salt);}
GPU void compare(const E *v,const E *other,u *out) {
    u k=group()*128+tid();
    u fail=(v[k].c0!=other[k].c0 || v[k].c1!=other[k].c1);
    if (fail) asm volatile("red.global.or.b32 [%0], %1;"::"l"(out),"r"(fail):"memory");
}
#endif
