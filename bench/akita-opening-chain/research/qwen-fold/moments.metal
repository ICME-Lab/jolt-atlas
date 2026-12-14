// Third application round only. Concatenate after projection.metal and range.metal.
// Each of the two partitions uses 20-bit row addresses and a 12-bit right key.
inline uint2 codes(device const uchar *src, uint i) {
    uint x = src[3 * i], y = src[3 * i + 1], z = src[3 * i + 2];
    return uint2(x + ((y & 15) << 8), (y >> 4) + (z << 4));
}
inline bool omit(uint2 c) { return c.x == c.y && c.x % 585 == 0; }
kernel void clear_counts(device atomic_uint *counts, uint i [[thread_position_in_grid]]) {
    atomic_store_explicit(&counts[i], 0, memory_order_relaxed);
}
kernel void count_words(device const uchar *src, device atomic_uint *counts,
                        uint i [[thread_position_in_grid]]) {
    uint2 c = codes(src, i);
    if (!omit(c))
        atomic_fetch_add_explicit(&counts[c.x + 4096 * (i >> 20)], 1, memory_order_relaxed);
}
kernel void starts(device atomic_uint *counts, device uint *off, uint i [[thread_position_in_grid]]) {
    if (i)
        return;
    uint n = 0;
    for (uint b = 0; b < 8192; b++) {
        off[b] = n;
        n += atomic_exchange_explicit(&counts[b], n, memory_order_relaxed);
    }
    off[8192] = n;
}
kernel void scatter_words(device const uchar *src, device atomic_uint *counts, device uint *keys,
                          uint i [[thread_position_in_grid]]) {
    uint2 c = codes(src, i);
    if (!omit(c)) {
        uint j = atomic_fetch_add_explicit(&counts[c.x + 4096 * (i >> 20)], 1, memory_order_relaxed);
        keys[j] = (c.y << 20) | (i & 0xfffff);
    }
}
kernel void powers(device const E *lut, device E *table, uint i [[thread_position_in_grid]]) {
    E x = addE(addE(lut[i], lut[i]), E(1, 0));
    E v = E(1, 0);
    for (uint j = 0; j < 9; j++) {
        table[9 * i + j] = v;
        v = mulE(v, x);
    }
}
kernel void right_moments(device const uint *off, device const uint *keys, device const E *table,
                          device const E *eq, device E *out, uint b [[threadgroup_position_in_grid]],
                          uint i [[thread_index_in_threadgroup]]) {
    E val[9];
    for (uint k = 0; k < 9; k++)
        val[k] = E(0);
    for (uint p = off[b] + i; p < off[b + 1]; p += 128) {
        uint rec = keys[p], row = (rec & 0xfffff) + ((b >> 12) << 20);
        E w = mulE(eq[row >> 7], eq[16384 + 128 + (row & 127)]);
        val[0] = addE(val[0], w);
        for (uint k = 1; k < 9; k++)
            val[k] = addE(val[k], mulE(w, table[9 * (rec >> 20) + k]));
    }
    threadgroup E tmp[4][9];
    for (uint k = 0; k < 9; k++) {
        E x = groupSum(val[k]);
        if (i % 32 == 0)
            tmp[i / 32][k] = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < 9)
        out[b * 9 + i] = addE(addE(tmp[0][i], tmp[1][i]), addE(tmp[2][i], tmp[3][i]));
}
kernel void cross_moments(device const E *table, device const E *right, device E *out,
                          uint i [[thread_position_in_grid]]) {
    uint b = i % 8192, m = i / 8192;
    uint r = m < 1 ? 0 : m < 4 ? 1 : m < 9 ? 2 : m < 16 ? 3 : 4;
    uint j = m - r * r, k = 2 * r - j;
    E v = mulE(table[9 * (b % 4096) + j], right[b * 9 + k]);
    E z = groupSum(v);
    if (i % 32 == 0)
        out[i / 32] = z;
}
kernel void combine(device const E *moments, constant ulong *coefficients, device E *result,
                    uint i [[thread_position_in_grid]]) {
    uint t = i / 32, m = i % 32;
    E x = E(0);
    if (m < 25) {
        E y = moments[m];
        ulong c = coefficients[t * 25 + m];
        x = E(mulp(y.x, c), mulp(y.y, c));
    }
    E z = groupSum(x);
    if (m == 0)
        result[t] = z;
}
