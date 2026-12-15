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
    device int *out [[buffer(6)]], device uint *gap [[buffer(7)]],
    device uint *slack [[buffer(8)]], device uint *winner [[buffer(9)]],
    constant uint4 &config [[buffer(10)]],
    uint query [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    uint count = query / 16 + 1, head = (query % 16) / 2;
    bool narrow = !config.x && small[query];
    threadgroup long scores[1024], peaks[4];
    threadgroup int weights[1024], totals[4];
    // I0163. Optional exact witness for the grouped Q10 prover.
    uint t = config.z, row = count - 1, h = query % 16;
    threadgroup uint first[4];
    threadgroup atomic_uint invalid;
    if (t && tid == 0) atomic_store_explicit(&invalid, 0u, memory_order_relaxed);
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
    uint pick=count;
    for (uint i=tid; i<count; i+=128) {
        int w=table[uint(min((m-scores[i])>>20,4095L))];
        if (t && scores[i]==m) pick=min(pick,i);
        weights[i]=w;
        d+=w;
    }
    if (t) {
        pick=simd_min(pick);
        if (lane==0) first[simd]=pick;
    }
    d=simd_sum(d);
    if (lane==0) totals[simd]=d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t) {
        pick=min(min(first[0],first[1]),min(first[2],first[3]));
        bool high=row>=t/2;
        uint r=high ? t-1-row : row;
        // Low rows own s<=r. Reflected strict prefixes own s>r.
        // A high row moves its chosen key out to the omitted diagonal.
        for (uint j=tid;j<(high ? row : count);j+=128) {
            uint s=high ? t-1-j : j;
            long dscore=m-scores[high && j==pick ? row : j];
            // Escape only the affected query. Recover exact wide
            // values on the host, including a displaced winner.
            if (dscore<0 || dscore>8589934591L)
                atomic_fetch_or_explicit(&invalid, 1u, memory_order_relaxed);
            else if (dscore>4294967295L)
                atomic_fetch_or_explicit(&invalid, 2u, memory_order_relaxed);
            gap[(h*(t/2)+r)*t+s]=uint(min(dscore,4294967295L));
        }
    }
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
    long rounded=n<0 ? -((-n+den-1)/den) : n/den;
    out[128*query+tid]=int(rounded);
    if (t) {
        long lo=n-den*rounded, hi=den-1-lo;
        if (lo<0 || hi<0 || den>254L*count)
            atomic_fetch_or_explicit(&invalid, 1u, memory_order_relaxed);
        // I0183. Keep both original buffers. For wide rows the second
        // slack is 2*Z-1-lo. The top bit marks a denominator and a key.
        bool extra=den>65536L;
        slack[128*query+tid]=extra ? uint(lo) : uint(lo) | (uint(hi)<<16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid==0) {
            uint code=extra ? 0x80000000u | (uint(den/2)<<10) | pick : pick;
            uint flags=atomic_load_explicit(&invalid,memory_order_relaxed);
            winner[query]=(flags & 1u) ? count : (code | ((flags & 2u)<<29));
        }
    }
}
