#pragma once
#include "product.cuh"

namespace qwen_cuda {

struct MaximumInput {
    const int64_t* scores;       // causal triangular entries of one head
    const uint16_t* winner;      // same bits as the native Shout indices
    const Ext *anchor, *maximum; // already reduced to the anchor
    unsigned tokens;
    akita_cuda::Duplex* transcript;
    AttentionWindow window{};
};
struct MaximumOutput {
    uint8_t* proof;
    Ext *key_point, *row_point, *bit_point;
    Ext *score, *winner_bits;
    unsigned* valid;
};
size_t maximum_workspace_bytes(MaximumInput in);
size_t maximum_proof_bytes(MaximumInput in);
cudaError_t record_maximum(MaximumInput in, MaximumOutput out, void* workspace,
                           size_t bytes, cudaStream_t stream);

} // namespace qwen_cuda
