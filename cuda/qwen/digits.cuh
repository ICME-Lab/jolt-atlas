#pragma once
#include "attention.cuh"

namespace qwen_cuda {

__device__ inline void emit(const Digits& dest, size_t index, uint64_t raw, unsigned* valid) {
    if (!dest.bits) return;
    if (dest.bits > 64) {
        atomicAnd(valid, 0u);
        return;
    }
    const uint64_t value = raw + dest.bias;
    if (dest.bits < 64 && value >> dest.bits) atomicAnd(valid, 0u);
    for (unsigned d = 0; d < (dest.bits + 3) / 4; ++d) {
        if (auto* column = dest.column[d]) column[index * (dest.stride[d] ? dest.stride[d] : 1)] = (value >> (4 * d)) & 15;
    }
}

} // namespace qwen_cuda
