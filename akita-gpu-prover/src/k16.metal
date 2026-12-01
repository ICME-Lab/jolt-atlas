#include <metal_stdlib>
using namespace metal;

// q = 2^128 - c. Coefficients use little-endian 32-bit limbs.
constant uint c = 0xffffa7f7u;
constant uint4 q = uint4(0x5809u, 0xffffffffu, 0xffffffffu, 0xffffffffu);

uint4 sum_words(uint4 a, uint4 b, thread bool &wrapped) {
    uint4 r;
    ulong carry = 0;
    for (uint i = 0; i < 4; ++i) {
        ulong value = ulong(a[i]) + b[i] + carry;
        r[i] = uint(value);
        carry = value >> 32;
    }
    wrapped = carry != 0;
    return r;
}

uint4 neg(uint4 a) {
    if (all(a == uint4(0))) return a;
    uint4 r;
    ulong borrow = 0;
    for (uint i = 0; i < 4; ++i) {
        ulong rhs = ulong(a[i]) + borrow;
        r[i] = uint(ulong(q[i]) - rhs);
        borrow = ulong(q[i]) < rhs;
    }
    return r;
}

uint4 add(uint4 a, uint4 b) {
    bool wrapped, reduced;
    uint4 r = sum_words(a, b, wrapped);
    uint4 smaller = sum_words(r, uint4(c, 0, 0, 0), reduced);
    return (wrapped || reduced) ? smaller : r;
}

struct Shape { uint degree, terms, count; };

kernel void k16_product(device const uint4 *key [[buffer(0)]],
                        device const uchar *selectors [[buffer(1)]],
                        device uint4 *output [[buffer(2)]],
                        constant Shape &shape [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= shape.count) return;
    uint group = i / shape.degree, coefficient = i % shape.degree;
    uint rows = shape.degree / 16;
    uint4 value = uint4(0);
    for (uint term = 0; term < shape.terms; ++term) {
        uint base = (group * shape.terms + term) * rows;
        for (uint row = 0; row < rows; ++row) {
            uint address = selectors[base + row];
            if (address == 16) continue;
            uint power = 16 * row + address;
            uint source = (coefficient + shape.degree - power) % shape.degree;
            uint4 x = key[term * shape.degree + source];
            value = add(value, coefficient < power ? neg(x) : x);
        }
    }
    output[i] = value;
}
