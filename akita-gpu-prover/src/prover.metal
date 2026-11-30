#include <metal_stdlib>
using namespace metal;

// Akita q128, little-endian limbs.
using F = uint4;
constant uint complement = 0xffffa7f7u;
inline F normalize(F x) {
    if (all(x.yzw == uint3(0xffffffffu)) && x.x >= 0x5809u)
        return F(x.x - 0x5809u, 0, 0, 0);
    return x;
}
inline F carry(F x, ulong n) {
    for (uint i = 0; i < 4; ++i) {
        n += x[i]; x[i] = uint(n); n >>= 32;
    }
    // An overflow here leaves x below 2^32.
    if (n) x.x += complement;
    return normalize(x);
}
inline F add(F x, F y) {
    ulong c = 0;
    for (uint i = 0; i < 4; ++i) {
        c += ulong(x[i]) + y[i]; x[i] = uint(c); c >>= 32;
    }
    return carry(x, c * complement);
}
inline F subq(F x, F y) {
    F neg = F(0x5809u, ~0u, ~0u, ~0u);
    ulong borrow = 0;
    for (uint i=0; i<4; ++i) {
        ulong d = ulong(y[i]) + borrow;
        borrow = ulong(neg[i]) < d; neg[i] -= uint(d);
    }
    return add(x, neg);
}
inline F mul(F x, F y) {
    uint t[8] = {};
    for (uint i=0; i<4; ++i) {
        ulong c=0;
        for (uint j=0; j<4; ++j) {
            c += ulong(x[i])*y[j] + t[i+j]; t[i+j]=uint(c); c>>=32;
        }
        t[i+4]=uint(c);
    }
    F z; ulong c=0;
    for (uint j=0;j<4;++j) {
        c += ulong(t[j+4])*complement + t[j]; z[j]=uint(c); c>>=32;
    }
    // First fold can have a full 32-bit carry.
    ulong tail = c * complement;
    ulong lo = ulong(z.x) + uint(tail); z.x=uint(lo);
    ulong hi = ulong(z.y) + (tail >> 32) + (lo >> 32); z.y=uint(hi);
    ulong a = ulong(z.z) + (hi >> 32); z.z=uint(a);
    ulong b = ulong(z.w) + (a >> 32); z.w=uint(b);
    return carry(z,(b >> 32)*complement);
}
inline F fold(F a, F b, F r) { return add(a,mul(subq(b,a),r)); }

// Layout [factor][token], with token bit zero bound last. Each product has
// its own coefficient. The equality factor is maintained once for all terms.
struct Shape { uint half_count, stride, terms, round; };
kernel void token_sum(device const F *maps, device const F *coeff, device const F *eq_suffix,
                      device F *partial, constant Shape &s, uint i [[thread_position_in_grid]]) {
    if(i>=s.half_count) return;
    F a=0, b=0, c=0;
    for(uint m=0;m<s.terms;++m) {
        device const F *f=maps+2*m*s.stride+i, *g=f+s.stride;
        F f0=*f, g0=*g, f1=f[s.half_count], g1=g[s.half_count];
        a=add(a,mul(coeff[m],mul(f0,g0)));
        b=add(b,mul(coeff[m],mul(f1,g1)));
        c=add(c,mul(coeff[m],mul(subq(f1,f0),subq(g1,g0))));
    }
    F w=eq_suffix[s.half_count-1+i];
    partial[3*i]=mul(a,w); partial[3*i+1]=mul(b,w); partial[3*i+2]=mul(c,w);
}
kernel void token_fold(device F *maps, device const F *random, constant Shape &s,
                       uint2 id [[thread_position_in_grid]]) {
    if(id.x>=s.half_count || id.y>=2*s.terms) return;
    device F *x=maps+id.y*s.stride+id.x;
    *x=fold(*x,x[s.half_count],random[s.round]);
}
kernel void token_weights(device const F *point, device F *weights, constant uint &bits,
                          uint i [[thread_position_in_grid]]) {
    if(i>=(1u<<bits)-1) return;
    uint n=31-clz(i+1), index=i+1-(1u<<n);
    F product=F(1,0,0,0);
    for(uint j=0;j<n;++j) {
        F p=point[bits-1-j];
        product=mul(product,(index>>j)&1 ? p : subq(F(1,0,0,0),p));
    }
    weights[i]=product;
}
constant uint iv[] = {
0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
constant uint rc[] = {
0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
0xe49b69c1u, 0xefbe4786u, 0xfc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x6ca6351u, 0x14292967u,
0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
inline uint rr(uint x,uint n) { return (x>>n)|(x<<(32-n)); }
inline uint swap32(uint x) { return as_type<uint>(as_type<uchar4>(x).wzyx); }
inline void hash_block(thread uint *h, thread uint *w) {
    uint a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],z=h[7];
    for(uint i=0;i<64;++i) {
        if(i>=16) {
            uint x=w[(i+1)%16], y=w[(i+14)%16];
            w[i%16]+=(rr(x,7)^rr(x,18)^(x>>3))+w[(i+9)%16]+(rr(y,17)^rr(y,19)^(y>>10));
        }
        uint t=z+(rr(e,6)^rr(e,11)^rr(e,25))+((e&f)^(~e&g))+rc[i]+w[i%16];
        uint u=(rr(a,2)^rr(a,13)^rr(a,22))+((a&b)^(a&c)^(b&c));
        z=g;g=f;f=e;e=d+t;d=c;c=b;b=a;a=t+u;
    }
    h[0]+=a;h[1]+=b;h[2]+=c;h[3]+=d;h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=z;
}
// SHA256(previous 32 bytes || q(0) || q(1) || quadratic coefficient).
// Field encodings are canonical little endian. State remains in device memory.
kernel void token_challenge(device const F *partial, device uint *digest, device F *proof,
                            device F *random, constant Shape &s, uint lane [[thread_index_in_threadgroup]]) {
    threadgroup F totals[128];
    for(uint k=0;k<3;++k) {
        F v=0;
        for(uint i=lane;i<s.half_count;i+=128) v=add(v,partial[3*i+k]);
        totals[lane]=v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint stride=64;stride;stride/=2) {
            if(lane<stride) totals[lane]=add(totals[lane],totals[lane+stride]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if(!lane) proof[3*s.round+k]=totals[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(lane) return;
    uint h[8],w[16];
    for(uint i=0;i<8;++i) { h[i]=iv[i]; w[i]=swap32(digest[i]); }
    for(uint i=0;i<8;++i) w[i+8]=swap32(proof[3*s.round+i/4][i%4]);
    hash_block(h,w);
    for(uint i=0;i<16;++i) w[i]=0;
    for(uint i=0;i<4;++i) w[i]=swap32(proof[3*s.round+2][i]);
    w[4]=0x80000000u; w[15]=640; hash_block(h,w);
    for(uint i=0;i<8;++i) digest[i]=swap32(h[i]);
    random[s.round]=normalize(F(digest[0],digest[1],digest[2],digest[3]));
}

// Contract token rows of X and output rows of W independently. Their
// remaining common axis is the input channel consumed by the sumcheck.
kernel void projection_maps(device const int *x, device const short *w,
                            device const F *token, device const F *channel,
                            device F *maps, constant uint4 &shape,
                            uint2 id [[thread_position_in_grid]]) {
    uint j=id.x;
    if(j>=shape.w) return;
    uint rows=id.y ? shape.y : shape.x;
    F sum=0;
    for(uint i=0;j<shape.z && i<rows;++i) {
        int v=id.y ? w[i*shape.z+j] : x[i*shape.z+j];
        F product=mul(id.y ? channel[i] : token[i],F(uint(abs(v)),0,0,0));
        sum=v<0 ? subq(sum,product) : add(sum,product);
    }
    maps[id.y*shape.w+j]=sum;
}
kernel void evaluation_weights(device const F *point, device F *out, constant uint2 &shape,
                               uint i [[thread_position_in_grid]]) {
    if(i>=shape.x) return;
    F w=F(1,0,0,0);
    for(uint j=0;j<shape.y;++j) {
        F p=point[shape.y-1-j];
        w=mul(w,(i>>j)&1 ? p : subq(F(1,0,0,0),p));
    }
    out[i]=w;
}
