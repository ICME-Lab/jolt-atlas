#include <metal_stdlib>
using namespace metal;

// Only multiplication by a base-field weight is required. Each
// component of the quadratic field follows exactly the same path.
constant ulong P = 0xffffffffffffffc5ul;
constant ulong mask32 = 0xfffffffful;
constant uint N = 1024;
using E = ulong2;
struct Limbs {
    short4 a, b;
};

inline ulong addp(ulong a, ulong b) {
    ulong s = a + b;
    return s + ((s < a || s >= P) ? 59ul : 0ul);
}
inline E addE(E a, E b) { return E(addp(a.x, b.x), addp(a.y, b.y)); }
inline ulong negp(ulong x) { return x ? P - x : 0ul; }
inline ulong times(ulong a, int x) {
    ulong u = ulong(abs(x));
    ulong low = (a & mask32) * u;
    ulong up = (a >> 32) * u + (low >> 32);
    ulong v = (low & mask32) | (up << 32);
    ulong s = addp(v >= P ? v - P : v, (up >> 32) * 59ul);
    return x < 0 ? negp(s) : s;
}
inline E mac(E s, E a, int x) { return addE(s, E(times(a.x, x), times(a.y, x))); }

kernel void modular(device const short *w, constant E *a, device E *out,
                    uint c [[thread_position_in_grid]]) {
    uint offset = (c / N) * N * N + c % N;
    E z = E(0);
    for (uint i = 0; i < N; i++)
        z = mac(z, a[i], w[offset + i * N]);
    out[c] = z;
}

inline short4 centered(ulong x) {
    constexpr ulong bias = 0x8000800080008000ul;
    ulong y = x + bias;
    if (y < x)
        y += 59;
    return as_type<short4>(y ^ bias);
}
kernel void prepare_limbs(constant E *a, device Limbs *d, uint i [[thread_position_in_grid]]) {
    d[i] = Limbs{centered(a[i].x), centered(a[i].y)};
}
// Arithmetic shifts propagate negative carries. The high term is
// bounded by the absolute sum check, well within a signed long.
inline ulong merge4(long4 v) {
    long l = v.x + 65536l * v.y;
    long h = v.z + 65536l * v.w + (l >> 32);
    ulong raw = (ulong(l) & mask32) | (ulong(h) << 32);
    long t = 59l * (h >> 32);
    return addp(raw >= P ? raw - P : raw, t >= 0 ? ulong(t) : negp(ulong(-t)));
}
template <typename W>
inline E limbs(device const W *w, constant Limbs *d, device const uint *ptr, device const ushort *extra,
               uint c) {
    uint offset = (c / N) * N * N + c % N;
    long4 a = long4(0), b = long4(0);
    for (uint start = 0; start < N; start += 512) {
        int4 x = int4(0), y = int4(0);
        for (uint i = start; i < start + 512; i++) {
            int v = int(w[offset + i * N]);
            x += int4(d[i].a) * v;
            y += int4(d[i].b) * v;
        }
        a += long4(x);
        b += long4(y);
    }
    if (sizeof(W) == 1) {
        for (uint k = ptr[c]; k < ptr[c + 1]; k++) {
            uint t = extra[k];
            int corr = (int(t >> 10) - 8) * 256;
            a += long4(int4(d[t % N].a) * corr);
            b += long4(int4(d[t % N].b) * corr);
        }
    }
    return E(merge4(a), merge4(b));
}
kernel void signed16(device const short *w, constant Limbs *d, device E *out,
                     uint c [[thread_position_in_grid]]) {
    out[c] = limbs(w, d, nullptr, nullptr, c);
}
kernel void signed8(device const char *w, constant Limbs *d, device E *out, device const uint *ptr,
                    device const ushort *extra, uint c [[thread_position_in_grid]]) {
    out[c] = limbs(w, d, ptr, extra, c);
}

kernel void prepare_subsets(constant E *a, device E *lut, uint t [[thread_position_in_grid]]) {
    E z = E(0);
    for (uint i = 0; i < 8; i++)
        if (t & (1u << i))
            z = addE(z, a[(t >> 8) * 8 + i]);
    lut[t] = z;
}
kernel void subsets(device const uchar *masks, constant E *a, device E *out, device const uint *ptr,
                    device const ushort *extra, device const E *lut, uint c [[thread_position_in_grid]]) {
    uint offset = (c / N) * N * N + 8 * (c % N);
    E sum[8];
    for (uint j = 0; j < 8; j++)
        sum[j] = E(0);
    for (uint b = 0; b < 128; b++) {
        for (uint j = 0; j < 8; j++)
            sum[j] = addE(sum[j], lut[b * 256 + masks[offset + b * N * 8 + j]]);
    }
    E z = E(negp(sum[7].x), negp(sum[7].y));
    for (int j = 6; j >= 0; j--)
        z = addE(addE(z, z), sum[j]);
    for (uint k = ptr[c]; k < ptr[c + 1]; k++) {
        uint t = extra[k];
        z = mac(z, a[t % N], (int(t >> 10) - 8) * 256);
    }
    out[c] = z;
}

// A stronger control: defer reduction without using the measured L1.
// 1024 * 2048 * (2^32 - 1) < 2^53 per signed accumulator.
inline ulong merge32(long l, long h) {
    h += l >> 32;
    ulong raw = (ulong(l) & mask32) | (ulong(h) << 32);
    long t = 59l * (h >> 32);
    return addp(raw >= P ? raw - P : raw, t >= 0 ? ulong(t) : negp(ulong(-t)));
}
inline void accumulate32(thread long2 &l, thread long2 &h, E a, int x) {
    l += long2(a & E(mask32)) * long(x);
    h += long2(a >> 32) * long(x);
}
template <typename W>
inline E wide(device const W *w, constant E *a, device const uint *ptr, device const ushort *extra,
              uint c) {
    uint offset = (c / N) * N * N + c % N;
    long2 l = long2(0), h = long2(0);
    for (uint i = 0; i < N; i++)
        accumulate32(l, h, a[i], int(w[offset + i * N]));
    if (sizeof(W) == 1) {
        for (uint k = ptr[c]; k < ptr[c + 1]; k++) {
            uint t = extra[k];
            accumulate32(l, h, a[t % N], (int(t >> 10) - 8) * 256);
        }
    }
    return E(merge32(l.x, h.x), merge32(l.y, h.y));
}
kernel void wide16(device const short *w, constant E *a, device E *out,
                   uint c [[thread_position_in_grid]]) {
    out[c] = wide(w, a, nullptr, nullptr, c);
}
kernel void wide8(device const char *w, constant E *a, device E *out, device const uint *ptr,
                  device const ushort *extra, uint c [[thread_position_in_grid]]) {
    out[c] = wide(w, a, ptr, extra, c);
}

// Project directly from the 128 x 8 row bands of the packed root.
// Eight lanes of equal parity share a column, two columns per 16 lanes.
// Host checks the L1 bound on each 512-row half, including padding.
template <bool packed>
inline void bands(device const short *w, constant Limbs *d, device E *out, uint i) {
    uint tile = i >> 13, top = (i >> 10) & 7, middle = (i >> 4) & 63;
    uint band = (i >> 1) & 7, bit = i & 1;
    uint base = (tile << 20) + (top << 17) + (middle << 4) + band * 2 + bit;
    if (!packed)
        base = (tile << 20) + (band << 17) + (top << 7) + 2 * middle + bit;
    int4 x = int4(0), y = int4(0);
    for (uint l = 0; l < 128; l++) {
        int v = w[base + 1024 * l];
        x += int4(d[128 * band + l].a) * v;
        y += int4(d[128 * band + l].b) * v;
    }
    x += simd_shuffle_xor(x, 2);
    y += simd_shuffle_xor(y, 2);
    x += simd_shuffle_xor(x, 4);
    y += simd_shuffle_xor(y, 4);
    long4 a = long4(x) + long4(simd_shuffle_xor(x, 8));
    long4 b = long4(y) + long4(simd_shuffle_xor(y, 8));
    if (!band)
        out[tile * 1024 + 128 * top + 2 * middle + bit] = E(merge4(a), merge4(b));
}

kernel void aligned_project(device const short *w, constant Limbs *d, device E *out,
                            uint i [[thread_position_in_grid]]) {
    bands<true>(w, d, out, i);
}
kernel void natural_bands(device const short *w, constant Limbs *d, device E *out,
                          uint i [[thread_position_in_grid]]) {
    bands<false>(w, d, out, i);
}

// Public-ID tiles are already covered by the embedding check.
// All 8192 lanes for one such tile take the same branch.
kernel void resident_project(device const short *w, constant Limbs *d, device E *out,
                             constant ushort &skip, uint i [[thread_position_in_grid]]) {
    if ((skip >> (i >> 13)) & 1)
        return;
    bands<true>(w, d, out, i);
}

// I0111. Two tiles share each ring. Keep the registered layout in
// place and return the application's original padded tile order.
kernel void column_project(device const short *w, constant Limbs *d, device E *out,
                           constant ushort *skip, constant uint &start,
                           uint block [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    uint localTile = block / 32, t = start + localTile;
    uint id = t < 420 ? t + t / 15 : t + 28;
    if ((skip[id >> 4] >> (id & 15)) & 1)
        return;
    uint c = (block & 31) * 32 + (tid & 31);
    uint base = (localTile / 2) * 2097152 + (localTile & 1) * 1024 + c;
    uint band = tid / 32;
    int4 x = int4(0), y = int4(0);
    // The last live tile holds 384 rows. Its partner is implicit zero.
    uint end = t == 568 ? min(384u, (band + 1) * 128) : (band + 1) * 128;
    for (uint r = band * 128; r < end; ++r) {
        int v = w[base + 2048 * r];
        x += int4(d[r].a) * v;
        y += int4(d[r].b) * v;
    }
    threadgroup int4 a[256], b[256];
    a[tid] = x;
    b[tid] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) {
        uint i = (tid & 31) + (tid / 32) * 128;
        a[i] += a[i + 32] + a[i + 64] + a[i + 96];
        b[i] += b[i + 32] + b[i + 64] + b[i + 96];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        long4 lo = long4(a[tid]) + long4(a[tid + 128]);
        long4 hi = long4(b[tid]) + long4(b[tid + 128]);
        out[id * N + c] = E(merge4(lo), merge4(hi));
    }
}
