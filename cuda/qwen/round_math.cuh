#pragma once

#include "fp64.cuh"

namespace qwen_cuda {

using akita_cuda::Ext;

constexpr Ext zero{0, 0};
constexpr Ext one{1, 0};

AKITA_HD bool is_zero(Ext x) {
    return (x.c0 | x.c1) == 0;
}

struct ProductSum {
    akita_cuda::DotProduct c0, c1;

    AKITA_HD void add(Ext a, Ext b) {
        c0.accumulate(a.c0, b.c0);
        c0.accumulate(akita_cuda::add(a.c1, a.c1), b.c1);
        c1.accumulate(a.c0, b.c1);
        c1.accumulate(a.c1, b.c0);
    }

    AKITA_HD Ext value() const { return {c0.value(), c1.value()}; }
};

struct RoundSums {
    Ext at_zero, leading, at_one;
};

AKITA_HD RoundSums operator+(RoundSums a, RoundSums b) {
    return {a.at_zero + b.at_zero, a.leading + b.leading, a.at_one + b.at_one};
}

AKITA_HD RoundSums operator*(RoundSums sums, Ext factor) {
    return {sums.at_zero * factor, sums.leading * factor, sums.at_one * factor};
}

struct RoundProducts {
    ProductSum at_zero, leading, at_one;

    AKITA_HD void add(Ext weight, Ext a0, Ext a1, Ext b0, Ext b1, bool need_one) {
        at_zero.add(weight * a0, b0);
        leading.add(weight * (a1 - a0), b1 - b0);
        if (need_one) at_one.add(weight * a1, b1);
    }

    AKITA_HD RoundSums value() const {
        return {at_zero.value(), leading.value(), at_one.value()};
    }
};

AKITA_HD uint64_t base_inverse(uint64_t x) {
    constexpr uint64_t modulus = akita_cuda::modulus;
    uint64_t result = 1;
    for (uint64_t power = modulus - 2; power != 0; power >>= 1) {
        if (power & 1) result = akita_cuda::reduce(akita_cuda::wide(result, x));
        x = akita_cuda::reduce(akita_cuda::wide(x, x));
    }
    return result;
}

// In Ext2 the generator squares to 2.
AKITA_HD Ext inverse(Ext x) {
    if (x.c0 == 1 && x.c1 == 0) return one;
    const Ext norm = x * Ext{x.c0, akita_cuda::sub(0, x.c1)};
    const Ext scale{base_inverse(norm.c0), 0};
    return Ext{x.c0, akita_cuda::sub(0, x.c1)} * scale;
}

struct RoundSamples {
    Ext at_zero, at_two, at_three;
};

// The CPU verifier derives g(1) from the incoming claim and g(0).
AKITA_HD RoundSamples compress(RoundSums sums, Ext claim, Ext eq_zero, Ext eq_one) {
    const Ext q0 = sums.at_zero;
    const Ext q1 = is_zero(eq_one)
        ? sums.at_one
        : (claim - eq_zero * q0) * inverse(eq_one);
    const Ext twice_leading = sums.leading + sums.leading;
    const Ext q2 = q1 + q1 - q0 + twice_leading;
    const Ext q3 = q2 + q1 - q0 + twice_leading + twice_leading;
    const Ext slope = eq_one - eq_zero;
    return {eq_zero * q0, (eq_one + slope) * q2, (eq_one + slope + slope) * q3};
}

AKITA_HD Ext evaluate(RoundSamples message, Ext claim, Ext point, bool cubic) {
    constexpr Ext inv2{(uint64_t{1} << 63) - 29, 0};
    constexpr Ext inv6{3074457345618258593ull, 0};
    const Ext q0 = message.at_zero;
    const Ext q1 = claim - q0;
    const Ext delta = q1 - q0;
    const Ext second = message.at_two - q1 - delta;
    const Ext pair = point * (point - one);
    Ext value = q0 + delta * point + second * inv2 * pair;
    if (cubic) {
        const Ext third = message.at_three - message.at_two - (message.at_two - q1) - second;
        value = value + third * inv6 * pair * (point - one - one);
    }
    return value;
}

} // namespace qwen_cuda
