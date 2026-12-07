#pragma once

// Adapted from Requant Network's binary_graph.cu, 65dd7c00496e50356b05f387313592536882f0ad.
// Keep the reduction, proof write, transcript and challenge store in one graph node.
// World uses two wide sums, split-equality scaling and a warp SHAKE128 transcript.
#include "../../kernels.cuh"

namespace bitz_cuda {

__global__ void finish_round(const WidePair* input, Index count, GkrState* state, F128* out,
                              unsigned axis) {
    __shared__ WidePair warps[threads / 32];
    auto sum = partial_sum(input, 0, count, warps);
    if (threadIdx.x < 32) {
        ShakeLane shake(state->shake);
        emit_sums(shake, out, sum, state->equality);
        const F128 r = shake.sample();
        if (!threadIdx.x) {
            state->next[axis] = r;
            state->equality = mul(state->equality, add({1, 0}, add(r, state->point[axis])));
        }
        shake.save(state->shake);
    }
}

} // namespace bitz_cuda
