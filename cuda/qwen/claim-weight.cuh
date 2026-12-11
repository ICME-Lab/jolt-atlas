#pragma once

#include "claims.cuh"
#include "operand.cuh"

namespace qwen_cuda {

__device__ inline Ext claim_equality(const Ext* point, unsigned bits, size_t index) {
    Ext out{1, 0};
    for (unsigned j = 0; j < bits; ++j)
        out = out * (index >> j & 1 ? point[j] : Ext{1, 0} - point[j]);
    return out;
}

__device__ inline Ext claim_axis_weight(BasisAxis a, size_t index) {
    size_t i = a.indices ? a.indices[index] : index / a.divisor % a.period;
    if (a.triangular) {
        const unsigned row = window_row(a.window, index);
        const unsigned rank = unsigned(index - a.window.pairs(row));
        i = a.triangular == 1 ? row : a.triangular == 2 ? rank : a.window.key(row, rank);
    }
    if (i == UINT32_MAX) return {};
    if (a.weights) return a.weights[i];
    if (a.cache) {
        const unsigned low = basis_low_bits(a.bits), high = a.bits - low;
        const size_t first = size_t{1} << low;
        const Ext value = a.cache[i & (first - 1)];
        return high ? value * a.cache[first + ((i >> low) & ((size_t{1} << high) - 1))] : value;
    }
    return claim_equality(a.point, a.bits, i);
}

__device__ inline Ext claim_tile_weight(ClaimWeightTiles tiles, size_t cell) {
    const auto tile = cell / claim_weight_tile_rows;
    const unsigned first = tiles.offsets[tile], last = tiles.offsets[tile + 1];
    Ext sum{};
    for (unsigned j = first; j < last; ++j) {
        const auto& form = tiles.forms[tiles.form_ids[j]];
        const size_t origin = form.start + form.source_offset * form.stride;
        if (cell < origin) continue;
        const size_t delta = cell - origin;
        const size_t i = delta / form.stride;
        const unsigned limb = unsigned(delta % form.stride);
        if (i >= form.count || limb >= max(1u, form.radix_limbs)) continue;
        Ext value = form.mixing ? *form.mixing * form.constant : form.constant;
        if (form.source_mixing) value = value * *form.source_mixing;
        const size_t position = form.padded_inner
            ? i / form.live_inner * form.padded_inner + i % form.live_inner : i + form.basis_offset;
        for (unsigned axis = 0; axis < form.dimensions; ++axis)
            value = value * claim_axis_weight(form.axis[axis], position);
        sum = sum + (limb ? value * Ext{uint64_t{1} << (4 * limb), 0} : value);
    }
    return sum;
}

} // namespace qwen_cuda
