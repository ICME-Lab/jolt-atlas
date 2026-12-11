#pragma once
#include "product.cuh"

namespace qwen_cuda {

// One head's input points and the bases for its terminal opening claims.
struct ScoreHead {
    const int32_t *query, *key;
    const Ext *query_point, *key_point;
    Ext *query_weights, *key_weights;
    unsigned sinks{}, recent{}; // zero recent width selects full causal attention
};

struct ScoreBatch {
    const ScoreHead* heads;
    unsigned count, tokens, width, query_stride, key_stride;
    const Ext *claim, *mixing;
    akita_cuda::Duplex* transcript;
    unsigned tiles{}; // zero selects the ordinary causal tile count
};

struct ScoreBatchOutput {
    uint8_t* proof;
    Ext *point, *terminal, *channel_weights;
    unsigned* valid;
};

size_t score_batch_workspace_bytes(ScoreBatch in);
cudaError_t record_score_batch(ScoreBatch in, ScoreBatchOutput out, void* workspace,
                               size_t bytes, cudaStream_t stream);

} // namespace qwen_cuda
