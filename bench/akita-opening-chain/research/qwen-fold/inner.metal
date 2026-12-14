#include <metal_stdlib>
using namespace metal;

// One NTT covers the 64 * 16 coefficients of a position. The first
// three octaves use registers, then exchange groups of eight twice.
// Twiddle i uses psi^bitReverse10(i). All intermediates are below 4p.
inline uint times(uint x, uint2 w, uint p) {
    return x*w.x - mulhi(x,w.y)*p;
}
inline uint trim(uint a, uint p) { return min(a, a-p); }
inline void ct(thread uint &x, thread uint &y, uint2 w, uint p) {
    uint u = trim(x,2*p);
    uint v = times(y,w,p);
    x = u+v;
    y = u+2*p-v;
}
inline void eight(thread uint *x, uint node, device const uint2 *roots, uint p) {
    uint2 w = roots[node];
    for (uint k=0;k<4;++k) ct(x[k],x[k+4],w,p);
    for (uint k=0;k<2;++k) {
        ct(x[k],x[k+2],roots[2*node],p);
        ct(x[k+4],x[k+6],roots[2*node+1],p);
    }
    for (uint k=0;k<4;++k) ct(x[2*k],x[2*k+1],roots[4*node+k],p);
}

inline void transform(thread uint *x, threadgroup uint *a, threadgroup uint *b,
                      device const uint2 *roots, uint p, uint t) {
    eight(x,1,roots,p);
    for (uint i=0;i<8;++i) a[t+128*i]=x[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint offset=(t>>4)*128+(t&15);
    for (uint i=0;i<8;++i) x[i]=a[offset+16*i];
    eight(x,8+(t>>4),roots,p);
    for (uint i=0;i<8;++i) b[offset+16*i]=x[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r=t>>1;
    for (uint i=0;i<8;++i) x[i]=b[16*r+2*i+(t&1)];
    eight(x,64+r,roots,p);
    // Exchange the upper four even coefficients for the lower four odd ones.
    // Both the setup and witness end in the same order, kept through the dot.
    for (uint i=0;i<4;++i) {
        uint u=x[i], v=x[i+4];
        uint z=simd_shuffle_xor((t&1) ? u : v,1);
        if (t&1) u=z; else v=z;
        ct(u,v,roots[512+8*r+4*(t&1)+i],p);
        a[t+128*(2*i)]=u;
        a[t+128*(2*i+1)]=v;
    }
    for (uint i=0;i<8;++i) x[i]=a[t+128*i];
}

kernel void inner_setup(device const uint2 *matrix [[buffer(0)]],
                        device const uint2 *roots [[buffer(1)]],
                        device uint2 *out [[buffer(2)]],
                        constant uint &p [[buffer(3)]],
                        uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup uint a[1024],b[1024];
    uint x[8];
    for (uint i=0;i<8;++i) {
        uint2 val=matrix[(g%4096)*1024+t+128*i];
        x[i]=trim(trim(trim((g>=4096) ? val.y : val.x,4*p),2*p),p);
    }
    transform(x,a,b,roots,p,t);
    for (uint i=0;i<8;++i) {
        uint v=trim(trim(x[i],2*p),p);
        out[g*1024+t+128*i]=uint2(v,uint((ulong(v)<<32)/p));
    }
}

kernel void inner_digit(device const uchar *data [[buffer(0)]],
                        device const uint2 *roots [[buffer(1)]],
                        device uint *out [[buffer(2)]],
                        constant uint &p [[buffer(3)]],
                        uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup uint a[1024],b[1024];
    uint x[8];
    // Physical order: 16 low coefficients, 4096 ring positions, 64 tail
    // coefficients, four blocks. Each aligned 3-byte word holds eight digits.
    uint start=6*((g/4096)*64*4096+(t/16)*4096+g%4096)+3*((t>>3)&1);
    for (uint i=0;i<8;++i) {
        uint at=start+i*8*4096*6;
        uint val=uint(data[at])+(uint(data[at+1])<<8)+(uint(data[at+2])<<16);
        x[i]=p+((val>>(3*(t&7)))&7)-4;
    }
    transform(x,a,b,roots,p,t);
    for (uint i=0;i<8;++i) out[g*1024+t+128*i]=x[i];
}

// Read both setup limbs once for the four independent source blocks.
kernel void inner_dot(device const uint *x [[buffer(0)]],device const uint2 *key [[buffer(1)]],
                      device uint2 *out [[buffer(2)]],constant uint &p [[buffer(3)]],
                      uint t [[thread_position_in_grid]]) {
    uint2 v[4]={0,0,0,0};
    uint a=(t/1024)*32768+t%1024;
    for (uint j=0;j<32;++j,a+=1024) {
        uint2 lo=key[a],hi=key[(1u<<22)+a];
        for (uint k=0;k<4;++k) {
            uint z=x[(k<<22)+a];
            v[k]+=uint2(times(z,lo,p),times(z,hi,p));
            v[k]=min(v[k],v[k]-2*p);
        }
    }
    for (uint k=0;k<4;++k) out[(k<<17)+t]=v[k];
}

kernel void inner_sum(device const uint2 *x [[buffer(0)]],device uint2 *out [[buffer(1)]],
                      constant uint &p [[buffer(3)]],uint t [[thread_position_in_grid]]) {
    uint a=(t/1024)*131072+t%1024;
    uint2 u=0;
    for (uint k=0;k<128;++k,a+=1024) {
        u+=x[a];
        u=min(u,u-2*p);
    }
    // Undo the last register permutation for the host inverse.
    uint lane=t%128, y=(t>>7)&7;
    uint f=16*(lane>>1)+8*(lane&1)+y;
    out[(t/1024)*1024+f]=min(u,u-p);
}
