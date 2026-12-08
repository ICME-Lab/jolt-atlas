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
