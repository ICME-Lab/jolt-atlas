#pragma once

#include <cuda_runtime.h>
#include <array>
#include <cstddef>
#include <cstdint>

namespace qwen_cuda {

struct TraceShape {
    unsigned tokens, hidden, heads, kv_heads, head_width, intermediate;
    unsigned activation_bits, weight_bits, q_gain_bits, k_gain_bits;
    unsigned exponent_shift, score_gap_bits, exponent_entries, exponent_max;
    uint64_t epsilon;
};

struct TraceInput {
    const int32_t* hidden;
    // Device pointer to the seven row-major projection matrices followed by
    // input, query, key and post-attention RMS gains.
    const int32_t* weights;
    const int32_t* cosine;
    const int32_t* sine;
    // Public v16 table including its trailing zero sentinel.
    const int32_t* exponent;
    const int32_t* silu;
    // The v16 public layout derives this from the SiLU table endpoint.
    bool check_silu_activation;
};

struct TraceOutput {
    int32_t* hidden;
    // Widths 1 through 4, exponent chunks, then SiLU chunks. A caller can
    // split this buffer at the admitted Akita selector shard boundaries.
    uint8_t* selectors;
    size_t selector_capacity;
    unsigned* valid;
};

struct TraceSizes {
    std::array<size_t, 4> range_digits{};
    size_t selectors{};
    size_t weights{};
};

struct TracePlan;

struct TraceWorkspace {
    // CUDA allocation aligned to at least 256 bytes. Different layer graphs
    // may share it when launched in order on the same stream.
    void* buffer{};
    size_t bytes{};
};

size_t trace_workspace_bytes(TraceShape shape);

cudaError_t trace_sizes(TraceShape shape, bool check_silu_activation, TraceSizes& sizes);
cudaError_t prepare_trace(TracePlan** plan, TraceShape shape, TraceInput input, TraceOutput output,
                          cudaStream_t stream, TraceWorkspace workspace = {});
cudaError_t launch_trace(const TracePlan* plan, cudaStream_t stream);
void free_trace(TracePlan* plan);

} // namespace qwen_cuda
