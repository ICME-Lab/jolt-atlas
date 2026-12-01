#include <metal_stdlib>
using namespace metal;

using F = uint4;
constant uint offset = 0xffffa7f7u;
constant F one = F(1, 0, 0, 0);

F words(F a, F b, thread bool &overflow) {
    ulong carry = 0;
    F out;
    for (uint i = 0; i < 4; ++i) {
        ulong v = ulong(a[i]) + b[i] + carry;
        out[i] = uint(v);
        carry = v >> 32;
    }
    overflow = carry != 0;
    return out;
}

F canonical(F a, bool overflow = false) {
    bool reduce;
    F folded = words(a, F(offset, 0, 0, 0), reduce);
    return overflow || reduce ? folded : a;
}

F add(F a, F b) {
    bool overflow;
    F sum = words(a, b, overflow);
    return canonical(sum, overflow);
}

F sub(F a, F b) {
    ulong borrow = 0;
    F out;
    for (uint i = 0; i < 4; ++i) {
        ulong v = ulong(b[i]) + borrow;
        out[i] = uint(ulong(a[i]) - v);
        borrow = ulong(a[i]) < v;
    }
    if (borrow) {
        borrow = offset;
        for (uint i = 0; i < 4; ++i) {
            ulong prior = out[i];
            out[i] = uint(prior - borrow);
            borrow = prior < borrow;
        }
    }
    return out;
}

F mul(F a, F b) {
    uint limbs[8] = {};
    for (uint i = 0; i < 4; ++i) {
        ulong carry = 0;
        for (uint j = 0; j < 4; ++j) {
            ulong v = ulong(a[i]) * b[j] + limbs[i+j] + carry;
            limbs[i+j] = uint(v);
            carry = v >> 32;
        }
        limbs[i+4] = uint(carry);
    }
    F folded;
    ulong carry = 0;
    for (uint i = 0; i < 4; ++i) {
        ulong v = ulong(limbs[4+i]) * offset + limbs[i] + carry;
        folded[i] = uint(v);
        carry = v >> 32;
    }
    ulong tail = carry * offset;
    return add(canonical(folded), F(uint(tail), uint(tail >> 32), 0, 0));
}

F fold(F a, F b, F r) { return add(a, mul(sub(b, a), r)); }
