// Append to projection.metal and range.metal. The PCS stores
// [block][extension component][64], independent of prover layout.
constant uint weightPartials = 38 * 8192;
constant uint earlyPartials = 6 * 4096;
constant uint wordCells = 1u << 24;
inline void writePartial(device ulong *out, uint n, E v) {
    uint a = (n & ~63u) * 2 + n % 64;
    out[a] = v.x;
    out[a + 64] = v.y;
}
// Input has only 569 tiles. Keep zero padding on the final tile.
kernel void permute_w(device const short2 *src, device short2 *dst, uint i [[thread_position_in_grid]]) {
    uint x = 2 * i;
    uint col = 2 * ((x >> 4) & 63) + 128 * ((x >> 17) & 7);
    uint row = ((x >> 10) & 127) + 128 * ((x >> 1) & 7);
    dst[i] = src[((x & ~0xfffffu) + row * 1024 + col) / 2];
}
inline uint digitIndex(uint x) {
    uint a = x < 6 * wordCells ? 4 : 2;
    uint cut = x < 6 * wordCells ? 12 : 13;
    uint hi = (x >> (cut + 6)) << (cut + 6);
    uint j = (x >> a) & 63;
    uint pos = (x >> 6) & ((1u << cut) - (1u << a));
    return hi + (j << cut) + pos + (x & ((1u << a) - 1));
}
kernel void decode4(device const uchar *digits, device char4 *out, constant Params &p [[buffer(10)]],
                    uint i [[thread_position_in_grid]]) {
    uint k = key(digits, p.mode ? digitIndex(i * 4) / 4 : i);
    out[i] = char4(uint4(k) >> uint4(0, 3, 6, 9) & uint4(7)) - char4(4);
}
// W consumes all ten row coordinates and the first low column.
// Split r into r[7..10] followed by r[0..7] inside Akita.
kernel void w_coefficients(constant E *a, constant E *point, device Limbs *table,
                           uint i [[thread_position_in_grid]]) {
    uint row = (i >> 4) + 128 * ((i >> 1) & 7);
    E v = mulE(a[row], (i & 1) ? point[0] : subE(E(1, 0), point[0]));
    table[i] = Limbs{centered(v.x), centered(v.y)};
}
kernel void direct_w(device const short *w, constant Limbs *coeff, device ulong *out,
                     uint i [[thread_position_in_grid]]) {
    uint j = i / 32, lane = i % 32;
    uint begin = (j >> 6) * 128 * 1024 + 16 * (j & 63);
    // 16 * 2048 * 32768 fits i32. Merge partial sums only at the end.
    long4 x = long4(0), y = long4(0);
    for (uint r = 0; r < 2048; r += 512) {
        int4 u = int4(0), v = int4(0);
        for (uint t = r + lane; t < r + 512; t += 32) {
            int d = w[begin + 1024 * (t >> 4) + (t & 15)];
            u += int4(coeff[t].a) * d;
            v += int4(coeff[t].b) * d;
        }
        x += long4(u);
        y += long4(v);
    }
    E z = groupSum(E(merge4(x), merge4(y)));
    if (!lane) {
        uint g = j / (15 * 512);
        uint index = g < 28 ? j + g * 512 : j + 28 * 512;
        writePartial(out, index, z);
    }
}
kernel void d_coefficients(constant E *point, device Limbs *coeff, uint i [[thread_position_in_grid]]) {
    E v = weight(point, i < 4096 ? 12 : 13, i < 4096 ? i : i - 4096);
    coeff[i] = Limbs{centered(v.x), centered(v.y)};
}
// One SIMD group per partial of D or H. Directly on the packed
// three-bit application source, without decoding an intermediate table.
kernel void direct_d(device const uchar *digits, device const Limbs *coeff, device ulong *out,
                     uint i [[thread_position_in_grid]]) {
    uint j = i / 32, lane = i % 32;
    bool early = j < earlyPartials;
    uint begin = early ? j * 4096 : 6 * wordCells + (j - earlyPartials) * 8192;
    uint offset = early ? 0 : 4096;
    int4 x = int4(0), y = int4(0);
    for (uint t = 4 * lane; t < (early ? 4096u : 8192u); t += 128) {
        uint k = key(digits, (begin + t) / 4);
        for (uint a = 0; a < 4; a++) {
            int d = int((k >> (3 * a)) & 7) - 4;
            x += int4(coeff[offset + t + a].a) * d;
            y += int4(coeff[offset + t + a].b) * d;
        }
    }
    E z = groupSum(E(merge4(long4(x)), merge4(long4(y))));
    if (!lane)
        writePartial(out, j, z);
}
// Reformat application states which already exist at rounds 1,12,13.
kernel void store_all(device const E *values, device ulong *out, uint i [[thread_position_in_grid]]) {
    E x = values[i];
    if (i >= weightPartials + 4 * 4096) {
        uint m = i < weightPartials + earlyPartials ? 4096 : 2048;
        uint local = (i - weightPartials) % m;
        if (local < 57 * (m / 64))
            x = subE(x, E(4, 0));
        else
            x = E(0);
    }
    writePartial(out, i, x);
}
// Derive the weight state directly from the proof's actual row projection.
kernel void first_w(device const E *row, constant E *point, device E *values,
                    uint i [[thread_position_in_grid]]) {
    values[i] = mixE(row[2 * i], row[2 * i + 1], point[0]);
}
// Unmeasured setup for the online storage-only control. Start from
// independently recomputed signed coordinates, restoring the +4 chart.
kernel void restore_d(device const ulong *src, device E *values, uint i [[thread_position_in_grid]]) {
    uint a = (i & ~63u) * 2 + i % 64;
    E x = E(src[a], src[a + 64]);
    if (i >= 4 * 4096)
        x = addE(x, E(4, 0));
    values[weightPartials + i] = x;
}
