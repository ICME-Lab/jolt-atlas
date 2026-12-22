#pragma once

#include "fp64.cuh"

namespace akita_cuda {

constexpr Ext one{1, 0};

struct Values {
    Ext witness, weight;
};

// Equality-weighted range terms and the linear relation are accumulated
// separately so the outer equality factor is applied once per block.
struct Partial {
    Ext range_one, range_linear, range_quadratic;
    Ext relation_one, relation_quadratic;
};

AKITA_HD Values fold_values(Values left, Values right, Ext r) {
    return {fold(left.witness, right.witness, r), fold(left.weight, right.weight, r)};
}

AKITA_HD Partial pair_terms(Values left, Values right, Ext eq, bool linear = true) {
    const Ext delta = right.witness - left.witness;
    return {
        eq * (right.witness * (right.witness + one)),
        eq * (delta * (left.witness + left.witness + one)),
        eq * square(delta),
        linear ? right.witness * right.weight : Ext{},
        linear ? delta * (right.weight - left.weight) : Ext{},
    };
}

AKITA_HD Partial digit_terms(int a, int b, Ext left, Ext right, Ext eq, bool linear = true) {
    const int delta = b - a;
    const Ext at_one = signed_digit(b);
    const Ext diff = signed_digit(delta);
    return {
        eq * signed_digit(b * (b + 1)),
        eq * signed_digit(delta * (2 * a + 1)),
        eq * signed_digit(delta * delta),
        linear ? at_one * right : Ext{},
        linear ? diff * (right - left) : Ext{},
    };
}

AKITA_HD Partial operator+(Partial a, Partial b) {
    return {a.range_one + b.range_one, a.range_linear + b.range_linear,
            a.range_quadratic + b.range_quadratic, a.relation_one + b.relation_one,
            a.relation_quadratic + b.relation_quadratic};
}

struct QuadLayout {
    unsigned bits;

    AKITA_HD unsigned mask() const { return (1u << bits) - 1; }
    AKITA_HD unsigned radix() const { return 2 * mask() + 1; }
    AKITA_HD int digit(unsigned code, unsigned position) const {
        return int((code >> (position * bits)) & mask()) - (1 << (bits - 1));
    }

    AKITA_HD Ext pair(unsigned code, unsigned pos, Ext r) const {
        return fold(signed_digit(digit(code, pos)), signed_digit(digit(code, pos + 1)), r);
    }

    AKITA_HD Ext quad(unsigned code, Ext r0, Ext r1) const {
        return fold(pair(code, 0, r0), pair(code, 2, r0), r1);
    }

    AKITA_HD Ext delta(unsigned code, Ext r0, Ext r1) const {
        Ext digits[4];
        for (unsigned j = 0; j < 4; ++j) {
            digits[j] = signed_digit(int(code % radix()) - int(mask()));
            code /= radix();
        }
        return fold(fold(digits[0], digits[1], r0), fold(digits[2], digits[3], r0), r1);
    }
};

// Each 32-bit limb can receive at most UINT32_MAX contributions. For trace
// moments this follows from the uint32_t term offsets: each term contributes
// at most once per coefficient. Other bins receive at most one per octet.
struct PrefixSum {
    unsigned long long low, high;

    AKITA_HD uint64_t value() const {
        const uint64_t shifted = uint64_t(high) << 32;
        const uint64_t sum = low + shifted;
        return reduce({sum, (high >> 32) + (sum < low)});
    }

    AKITA_HD void merge(PrefixSum other) {
        low += other.low;
        high += other.high;
    }
};

struct PrefixMass {
    PrefixSum c0, c1;

    AKITA_HD Ext value() const { return {c0.value(), c1.value()}; }

    AKITA_HD void merge(PrefixMass other) {
        c0.merge(other.c0);
        c1.merge(other.c1);
    }
};

AKITA_HD Partial norm_class_terms(QuadLayout layout, unsigned code, Ext even, Ext odd,
                                  Ext tau1, Ext tau2, Ext r0, Ext r1, unsigned round) {
    if (round == 2) {
        const Ext value = layout.quad(code, r0, r1);
        const Ext norm = value * (value + one);
        return {odd * norm, (odd - even) * norm, {}, {}, {}};
    }
    const Ext mass = fold(even, odd, tau2);
    if (round == 0) {
        return digit_terms(layout.digit(code, 0), layout.digit(code, 1), {}, {}, mass * (one - tau1), false)
             + digit_terms(layout.digit(code, 2), layout.digit(code, 3), {}, {}, mass * tau1, false);
    }
    return pair_terms({layout.pair(code, 0, r0), {}}, {layout.pair(code, 2, r0), {}}, mass, false);
}

AKITA_HD Partial norm_delta_terms(QuadLayout layout, unsigned code, Ext mass, Ext r0, Ext r1) {
    const Ext quadratic = mass * square(layout.delta(code, r0, r1));
    return {{}, Ext{} - quadratic, quadratic, {}, {}};
}

AKITA_HD Partial relation_moment_terms(Ext mass_left, Ext mass_right, Ext weight_left, Ext weight_right) {
    return {{}, {}, {}, mass_right * weight_right, (mass_right - mass_left) * (weight_right - weight_left)};
}

AKITA_HD Partial sparse_terms(Values left, Values right, Ext binary_left, Ext binary_right) {
    const Ext delta = right.witness - left.witness;
    const Ext binary_delta = binary_right - binary_left;
    const Ext d2 = square(delta);
    const Ext range_linear = delta * (left.witness + left.witness + one);
    // Use the range-quadratic slot for the sparse cubic, which is collected
    // separately from the equality-weighted dense range polynomial.
    return {
        {}, {}, binary_delta * d2,
        right.witness * (right.weight + binary_right * (right.witness + one)),
        delta * (right.weight - left.weight) + binary_left * d2 + binary_delta * range_linear,
    };
}

struct Coefficients {
    Ext constant, linear, quadratic, cubic;
};

AKITA_HD Coefficients coefficients(Partial sum, Ext claim, Ext prefix, Ext tau) {
    const Ext tau_slope = tau + tau - one;
    const Ext at_one = sum.relation_one + tau * (prefix * sum.range_one);
    const Ext constant = claim - at_one;
    const Ext quadratic = sum.relation_quadratic +
        prefix * ((one - tau) * sum.range_quadratic + tau_slope * sum.range_linear);
    const Ext cubic = prefix * (tau_slope * sum.range_quadratic);
    return {constant, at_one - constant - quadratic - cubic, quadratic, cubic};
}

}  // namespace akita_cuda
