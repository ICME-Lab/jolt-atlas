#pragma once

#include "fp64.cuh"

namespace akita_cuda {

AKITA_HD Ext times_two(Ext x) { return x + x; }
AKITA_HD Ext times_four(Ext x) { return times_two(times_two(x)); }
AKITA_HD Ext times_six(Ext x) { return times_two(x) + times_four(x); }

template <unsigned Degree>
AKITA_HD Ext range_polynomial(Ext x) {
    const Ext lower = x * (x - Ext{2, 0});
    if constexpr (Degree == 2) return lower;
    return lower * ((x - Ext{6, 0}) * (x - Ext{12, 0}));
}

// The direct range leaf sends the nonconstant Taylor coefficients of
// Q(left + X * (right - left)), before multiplying by the equality weight.
template <unsigned Degree, bool Linear = true>
AKITA_HD void range_terms(Ext* out, Ext left, Ext right, Ext eq) {
    const Ext delta = right - left;
    if constexpr (Degree == 2) {
        const Ext weighted_delta = eq * delta;
        if constexpr (Linear) out[0] = times_two((left - Ext{1, 0}) * weighted_delta);
        out[1] = delta * weighted_delta;
    } else {
        const Ext shifted = left - Ext{5, 0};
        const Ext shifted_squared = square(shifted);
        const Ext delta_squared = square(delta);
        const Ext weighted_square = eq * delta_squared;
        if constexpr (Linear) {
            out[0] = times_four(((shifted_squared - Ext{21, 0}) * shifted - Ext{16, 0}) * (eq * delta));
        }
        out[1] = times_six((shifted_squared - Ext{7, 0}) * weighted_square);
        out[2] = times_four(shifted * (weighted_square * delta));
        out[3] = weighted_square * delta_squared;
    }
}

AKITA_HD Ext range_image(unsigned class_id) { return {class_id * (class_id + 1), 0}; }

}  // namespace akita_cuda
