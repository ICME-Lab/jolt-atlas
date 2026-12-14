#include <metal_stdlib>
using namespace metal;

// Each lane contributes four products. The low 25 bits of 32 lanes sum
// to less than 2^30. Even the full signed 24-bit input fits after splitting.
inline long score_wide(int4 x, int4 y) {
    long4 z = long4(x) * long4(y);
    long t = z.x + z.y + z.z + z.w;
    int hi = simd_sum(int(t >> 25));
    int lo = simd_sum(int(t & 33554431L));
    return long(hi) * 33554432L + lo;
}

kernel void integer_prefix(
    device const int4 *q [[buffer(0)]], device const int4 *k [[buffer(1)]],
    device const int *v [[buffer(2)]], device const int *table [[buffer(3)]],
    device const int *small [[buffer(4)]], device const int *vmax [[buffer(5)]],
    device int *out [[buffer(6)]], constant uint4 &config [[buffer(10)]],
    uint query [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    uint count = query / 16 + 1, head = (query % 16) / 2;
    bool narrow = !config.x && small[query];
    threadgroup long scores[1024], peaks[4];
    threadgroup int weights[1024], totals[4];
    int4 x = q[query*32 + lane];
    long m = -(1L << 54);
    for (uint i=simd; i<count; i+=4) {
        int4 y = k[(i*8 + head)*32 + lane];
        long z;
        if (narrow) {
            int4 a = x*y;
            z = simd_sum(a.x + a.y + a.z + a.w);
        } else {
            z = score_wide(x,y);
        }
        m = max(m,z);
        if (lane==0) scores[i]=z;
    }
    if (lane==0) peaks[simd]=m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m=max(max(peaks[0],peaks[1]),max(peaks[2],peaks[3]));
    int d=0;
    for (uint i=tid; i<count; i+=128) {
        int w=table[uint(min((m-scores[i])>>20,4095L))];
        weights[i]=w;
        d+=w;
    }
    d=simd_sum(d);
    if (lane==0) totals[simd]=d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long den=totals[0]+totals[1]+totals[2]+totals[3];
    uint offset=head*128+tid;
    long value=0;
    if (!config.x && den*vmax[head]<=2147483647L) {
        int sum=0;
        for (uint i=0;i<count;++i)
            if (weights[i]) sum+=weights[i]*v[i*1024+offset];
        value=sum;
    } else {
        for (uint i=0;i<count;++i)
            if (weights[i]) value+=long(weights[i])*v[i*1024+offset];
    }
    // C++ division truncates towards zero. The specified operation is floor.
    long n=2*value+den;
    den*=2;
    out[128*query+tid]=int(n<0 ? -((-n+den-1)/den) : n/den);
}

