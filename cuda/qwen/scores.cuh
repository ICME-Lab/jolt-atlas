#pragma once
#include "product.cuh"

namespace qwen_cuda {

// Reduces a head's masked QK evaluation at separate query and key points.
// Offsets already select the Q head and its shared K head.
struct ScoreClaim {
    const int32_t *query, *key;
    const Ext *query_point, *key_point, *claim;
    unsigned tokens, width, query_stride, key_stride;
    akita_cuda::Duplex* transcript;
};

struct ScoreClaimOutput {
    uint8_t* proof;
    Ext* point; // channel coordinates followed by the dyadic tile coordinates
    Ext *terminal, *channel_weights, *query_weights, *key_weights;
    unsigned* valid;
};

size_t score_claim_workspace_bytes(ScoreClaim in);
cudaError_t record_score_claim(ScoreClaim in, ScoreClaimOutput out, void* workspace,
                              size_t bytes, cudaStream_t stream);

} // namespace qwen_cuda
