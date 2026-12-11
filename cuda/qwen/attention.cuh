#pragma once

#include <cublas_v2.h>
#include <cstddef>
#include <cstdint>
#include "attention-window.cuh"

namespace qwen_cuda {

struct AttentionShape {
    unsigned tokens, heads, kv_heads, width, tile_rows;
    unsigned activation_bits, limbs, exponent_shift, exponent_entries;
    unsigned exponent_limbs{2};
    bool quotient_lookup{};
    const unsigned* windows{}; // host list, one recent width per query head
};

// Each byte destination holds one native 16-way index per input element.
// Narrow leading digits use fewer than four bits when required by v16.
struct Digits {
    uint8_t* column[16]{};
    unsigned stride[16]{}; // zero denotes unit stride
    unsigned bits{};
    uint64_t bias{};
};

// Device view for a single (head, query row). Gap and address elements are
// indexed by visible key. Quotient and remainder elements are indexed by channel.
struct AttentionRow {
    uint8_t* winner[16]; // each nonnull destination encodes a single bit
    Digits gap_low, gap_excess, address, denominator;
    Digits quotient, remainder, remainder_limit;
};

struct AttentionInput {
    const int32_t* query; // [token][head][channel], after Q RMSNorm and RoPE
    const int32_t* key;   // [token][kv_head][channel], after K RMSNorm and RoPE
    const int32_t* value; // [token][kv_head][channel]
    const int32_t* exponent;
};

struct AttentionOutput {
    int32_t* value; // [token][head][channel]
    const AttentionRow* rows; // device, [head][token]
    unsigned* valid; // initialized to one by the caller
    int64_t* retained_scores{}; // optional, [head][causal pair]
    int64_t* retained_maximum{}; // optional, [head][token]
    uint16_t* retained_winner{}; // optional, [head][token]
};

size_t attention_workspace_bytes(AttentionShape shape);

// Set the handle to this stream in host pointer mode before recording.
// Workspace has CUDA allocation alignment and remains live through replay.
cublasStatus_t record_attention(cublasHandle_t handle, cudaStream_t stream, AttentionShape shape,
                               AttentionInput input, AttentionOutput output,
                               void* workspace, size_t workspace_bytes);

} // namespace qwen_cuda
