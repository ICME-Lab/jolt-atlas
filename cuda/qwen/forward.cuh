#pragma once
#include "projection.cuh"

namespace qwen_cuda {

struct NormDigits { Digits rows[7], entries[5]; };
struct RotaryDigits { Digits remainder, quotient; };
struct ProjectionDigits { Digits remainder, quotient; };

struct ForwardShape {
    AttentionShape attention;
    unsigned hidden, intermediate, weight_bits, weight_limbs;
    unsigned q_gain_bits, k_gain_bits, projection_rows;
    uint64_t epsilon;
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
};

struct ForwardDigits {
    Digits input, residual;
    NormDigits normal[4];
    ProjectionDigits projection[7];
    RotaryDigits rotary[2];
    Digits silu[6]; // lower, upper, remainder, quotient, activation, address
};

size_t forward_workspace_bytes(ForwardShape shape);
ProjectionShape forward_projection_shape(ForwardShape shape, unsigned projection);
cublasStatus_t record_forward(cublasHandle_t handle, cudaStream_t stream,
    ForwardShape shape, ForwardInput input, ForwardTrace trace, const ForwardDigits& digits,
    void* workspace, size_t workspace_bytes);

} // namespace qwen_cuda
