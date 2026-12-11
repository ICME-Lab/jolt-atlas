#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace qwen_cuda {

// The CPU verifier stores public operand geometry in 256-entry blocks.
struct SequenceBlock {
    uint64_t first, stride;
    const uint64_t* explicit_values;
};

__device__ inline uint64_t sequence_value(const SequenceBlock* blocks, size_t index) {
    const auto block = blocks[index / 256];
    const unsigned offset = index % 256;
    return block.explicit_values ? block.explicit_values[offset] : block.first + block.stride * offset;
}

__device__ inline size_t causal_row(size_t index) {
    size_t row = size_t((sqrt(8.0 * double(index) + 1.0) - 1.0) * 0.5);
    if (row * (row + 1) / 2 > index) --row;
    if ((row + 1) * (row + 2) / 2 <= index) ++row;
    return row;
}

struct DigitPlane { size_t start, stride; };

} // namespace qwen_cuda
