#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include "round_math.cuh"

namespace qwen_cuda {

constexpr unsigned shout_lanes = 16;
constexpr uint8_t absent = 255;

struct LaneSums {
    Ext lane[shout_lanes];
};

// The weights are for one compact source span, for example the digit
// coefficients, one table read, or equality at one range width. Each row
// names one lane. Indices 0..15 are live, and 255 is public zero padding.
size_t shout_scratch(size_t rows);
cudaError_t record_lane_sums(const uint8_t* keys, const Ext* weights, size_t rows,
                             LaneSums* scratch, LaneSums* sums, unsigned* invalid,
                             cudaStream_t stream);

} // namespace qwen_cuda
