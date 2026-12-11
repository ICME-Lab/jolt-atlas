#pragma once
#include "product.cuh"

namespace qwen_cuda {

__device__ inline Ext column_value(ProductColumn c, size_t index) {
    if (index >= c.live) return {};
    if (c.pitch) {
        const size_t column = index % c.pitch;
        if (column >= c.width) return {};
        const size_t row = index / c.pitch;
        if (c.causal) {
            const auto rank = c.window.rank(unsigned(row), unsigned(column));
            if (rank == unsigned(-1)) return {};
            index = c.window.pairs(unsigned(row)) + rank;
        } else index = row * c.row_stride + (c.broadcast ? 0 : column);
    }
    if (c.indices) {
        index = c.indices[index];
        if (index == UINT32_MAX) return {};
    }
    if (c.sequence) {
        const uint64_t value = sequence_value(c.sequence, index);
        if (c.sequence_public)
            return {value >> 63 ? akita_cuda::sub(0, uint64_t{0} - value) : value, 0};
        if (value == UINT64_MAX) return {};
        index = value;
    }
    index = c.start + index * c.stride;
    if (c.causal_pairs) {
        const size_t head = c.windows ? window_head(c.windows, c.window_heads, index) : index / c.causal_pairs;
        const auto window = c.windows ? c.windows[head] : AttentionWindow{0, head * c.causal_pairs};
        index -= window.offset;
        if (c.head_rows) index = head * c.head_rows + window_row(window, index);
        else c.packed += head;
    }
    if (c.extension) return c.extension[index];
    if (c.base) return {c.base[index], 0};
    if (c.digit) return {c.digit[index], 0};
    if (c.signed_word) return akita_cuda::signed_digit(c.signed_word[index]);
    if (c.score) {
        const int64_t value = c.score[index];
        const uint64_t bits = uint64_t(value);
        return {value < 0 ? akita_cuda::sub(0, uint64_t{0} - bits) : bits, 0};
    }
    if (c.packed) {
        const auto& packed = *c.packed;
        uint64_t code = 0;
        for (unsigned d = 0; d < packed.count; ++d) {
            const unsigned stride = packed.stride[d] ? packed.stride[d] : 1;
            code |= uint64_t(packed.digit[d][index * stride] & 15) << (4 * d);
        }
        if (packed.table) return code < packed.entries ? akita_cuda::signed_digit(packed.table[code]) : Ext{};
        return {akita_cuda::sub(code, packed.bias), 0};
    }
    return c.constant;
}

} // namespace qwen_cuda
