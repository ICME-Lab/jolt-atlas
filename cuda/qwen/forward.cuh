#pragma once
#include "projection.cuh"

namespace qwen_cuda {

struct NormDigits { Digits rows[10], entries[4]; };
struct RotaryDigits { Digits remainder, quotient; };
struct ProjectionDigits { Digits remainder, quotient; };

struct ForwardShape {
    AttentionShape attention;
    unsigned hidden, intermediate, weight_bits, weight_limbs;
    unsigned q_gain_bits, k_gain_bits, projection_rows;
    uint64_t epsilon;
    bool compact_nonlinear{};
    unsigned gated_bits{30};
    bool mlp_q8{};
};

struct ForwardInput {
    const int32_t *hidden, *gain[4], *cosine, *sine, *exponent, *silu;
    const int8_t* weight[7]; // prepared by record_projection_weights
};

struct ForwardTrace {
    int32_t *normal, *query, *key, *value, *attended, *attention_output, *residual;
    int32_t *mlp_normal, *gate, *up, *gated, *output;
    int64_t* attention_scores;
    const AttentionRow* attention_rows;
    unsigned* valid;
    int64_t* attention_maximum{};
    uint16_t* attention_winner{};
    int32_t* raw_query{};
    int32_t* raw_key{};
    uint64_t* down_projection_stamps{};
};

struct ForwardDigits {
    Digits input, residual;
    NormDigits normal[4];
    ProjectionDigits projection[7];
    RotaryDigits rotary[2];
    Digits silu[6]; // magnitude, unused, remainder, quotient, activation, address
};

enum ForwardBoundary {
    input_normalization, qkv_projection, qk_rotation, attention_value,
    attention_residual, mlp_gate_up, mlp_silu, down_projection, forward_boundaries
};

struct SelectorWrite {
    size_t first, count, stride;
    ForwardBoundary ready;
};

size_t forward_workspace_bytes(ForwardShape shape);
ProjectionShape forward_projection_shape(ForwardShape shape, unsigned projection);
cublasStatus_t record_forward(cublasHandle_t handle, cudaStream_t stream,
    ForwardShape shape, ForwardInput input, ForwardTrace trace, const ForwardDigits& digits,
    void* workspace, size_t workspace_bytes, const cudaEvent_t* boundaries = nullptr);

} // namespace qwen_cuda
