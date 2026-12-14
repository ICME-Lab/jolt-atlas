// Concatenate after projection.metal. Replays the D range terms
// of rounds 3-10 with the row-first proof's actual field elements.
struct Params {
    uint j, k, mode, n;
};
inline E subE(E x, E y) { return x - y - select(E(0), E(59), x < y); }
inline ulong mulp(ulong x, ulong y) {
    ulong hi = mulhi(x, y), lo = x * y;
    ulong a = lo + 59ul * hi, b = mulhi(hi, 59ul) + ulong(a < lo);
    return addp(a >= P ? a - P : a, b * 59ul);
}
inline E mulE(E x, E y) {
    ulong u = mulp(x.x, y.x), v = mulp(x.y, y.y);
    E both = E(addp(u, addp(v, v)), mulp(addp(x.x, x.y), addp(y.x, y.y)));
    return subE(both, E(0, addp(u, v)));
}
inline E mixE(E x, E y, E p) { return addE(x, mulE(subE(y, x), p)); }
// The constants are 1/2 and 1/4 modulo 2^64-59.
// For u^2=2, the real coefficient is (a+b)(a+2b)-3ab.
#ifdef ATLAS_SQUARE
constant ulong halfp = 9223372036854775779ul;
constant ulong quarterp = 13835058055282163668ul;
inline E squareE(E x) {
    ulong ab=mulp(x.x,x.y), twice=addp(ab,ab);
    ulong s=addp(x.x,x.y), product=mulp(s,addp(s,x.y));
    return E(addp(product,negp(addp(twice,ab))),twice);
}
inline E root8(E x) {
    E t=squareE(addE(x,E(halfp,0)));
    E p=subE(squareE(subE(t,E(quarterp+5,0))),E(21,0));
    return subE(squareE(p),E(times(t.x,64),times(t.y,64)));
}
#endif
inline E root(E x, uint mode) {
#ifdef ATLAS_SQUARE
    if (mode == 2) return root8(x);
#endif
    E s = mulE(x, addE(x, E(1, 0)));
    if (mode == 0)
        return mulE(mulE(mulE(s, subE(s, E(2, 0))), subE(s, E(6, 0))), subE(s, E(12, 0)));
    E q = mulE(s, subE(s, E(12, 0))), dbl = addE(s, s);
    return mulE(q, addE(q, addE(addE(dbl, dbl), E(12, 0))));
}
inline E weight(constant E *a, uint n, uint i) {
    E v = E(1, 0);
    for (uint j = 0; j < n; j++) {
        E r = a[j];
        v = mulE(v, (i & (1u << j)) ? r : subE(E(1, 0), r));
    }
    return v;
}
kernel void init_table(constant E *point, device E *lut, constant E *tau, device E *eq,
                       uint i [[thread_position_in_grid]]) {
    if (i < 4096) {
        E v[4];
        for (uint t = 0; t < 4; t++)
            v[t] = subE(E((i >> (3 * t)) % 8, 0), E(4, 0));
        lut[i] = mixE(mixE(v[0], v[1], point[0]), mixE(v[2], v[3], point[0]), point[1]);
    }
    eq[i] = weight(tau + 10, 14, i);
    if (i < 256)
        for (uint j = 2; j <= 9; j++) {
            uint n = 1u << (9 - j);
            if (i < n)
                eq[16384 + n + i] = weight(tau + j + 1, 9 - j, i);
        }
}
kernel void grow_table(device E *lut, constant E *point, constant Params &p [[buffer(10)]],
                       uint i [[thread_position_in_grid]]) {
    E y = mulE(lut[i], point[p.j]);
    lut[i] = subE(lut[i], y);
    lut[p.n + i] = y;
}
inline uint key(device const uchar *src, uint i) {
    uint k = (3 * i) >> 1;
    return ((uint(src[k]) | (uint(src[k + 1]) << 8)) >> ((i & 1) * 4)) & 4095;
}
inline E readCell(device const uchar *src, device const E *lut, device const E *t, uint i, uint j, uint k) {
    if (j >= k)
        return t[i];
    uint words = 1u << (j - 2);
    E s = E(0);
    for (uint b = 0; b < words; b++)
        s = addE(s, lut[b * 4096 + key(src, i * words + b)]);
    return s;
}
kernel void initial(device const uchar *src, device const E *lut, device E *t,
                    uint i [[thread_position_in_grid]]) {
    t[i] = lut[key(src, i)];
}
kernel void advance(device const uchar *src, device const E *lut, device const E *t, device E *u,
                    constant E *point, constant Params &p [[buffer(10)]],
                    uint i [[thread_position_in_grid]]) {
    E a = readCell(src, lut, t, 2 * i, p.j, p.k), b = readCell(src, lut, t, 2 * i + 1, p.j, p.k);
    u[i] = mixE(a, b, point[p.j]);
}
inline E groupSum(E x) {
    for (ushort n = 16; n != 0; n >>= 1)
        x = addE(x, as_type<E>(simd_shuffle_down(as_type<uint4>(x), n)));
    return x;
}
kernel void observe(device const uchar *src, device const E *lut, device const E *t, device const E *eq,
                    device E *out, constant E *tau, constant Params &p [[buffer(10)]],
                    uint i [[thread_position_in_grid]]) {
    E a = readCell(src, lut, t, 2 * i, p.j, p.k), b = readCell(src, lut, t, 2 * i + 1, p.j, p.k);
    if (p.mode == 3) {
        E z = groupSum(addE(a, b));
        if ((i & 31) == 0)
            out[i / 32] = z;
        return;
    }
    uint w = 1u << (9 - p.j);
    E q = mulE(eq[i / w], eq[16384 + w + i % w]);
    uint count = p.mode == 2 ? 8 : 9;
    E d = subE(b, a), x = b;
    for (uint s = 0; s < count; s++) {
        if (s)
            x = addE(x, d);
        E sample = s ? x : ((p.mode == 2 && all(tau[p.j] == E(0))) ? b : a);
        E z = groupSum(mulE(q, root(sample, p.mode)));
        if ((i & 31) == 0)
            out[s * (p.n / 32) + i / 32] = z;
    }
}
kernel void reduce_sum(device const E *src, device E *dst, constant Params &p [[buffer(10)]],
                       uint i [[thread_position_in_grid]]) {
    uint j = i / p.n;
    E z = groupSum(src[i]);
    if ((i & 31) == 0)
        dst[j * (p.n / 32) + (i % p.n) / 32] = z;
}
kernel void finish_sum(device const E *src, device E *result, constant Params &p [[buffer(10)]],
                       uint i [[thread_position_in_grid]]) {
    E v = groupSum((i % 32) < p.n ? src[(i / 32) * p.n + i % 32] : E(0));
    if ((i & 31) == 0)
        result[(p.j - 2) * 9 + i / 32] = v;
}
