#pragma once
#include "product.cuh"

namespace qwen_cuda {

struct ProjectionProofJob {
    ProductColumn activations, weights; // token × inner, output × inner
    unsigned tokens, width, inner, shift;
    unsigned first_result, result_count;
    const Ext* given_point{};
};
struct ProjectionProofResult {
    ProductColumn values; // token × output, including only live cells
    int64_t coefficient;
    unsigned job;
    const Ext* given{};
};
struct ProjectionBatch {
    const ProjectionProofJob* jobs;
    const ProjectionProofResult* results;
    unsigned count, result_count, max_tokens, max_output, inner_variables;
    akita_cuda::Duplex* transcript;
    bool given_points{};
};
struct ProjectionBatchOutput {
    uint8_t* proof;
    Ext *token_point, *output_point, *inner_point, *result_values, *terminal_values;
    unsigned* valid;
};

size_t projection_batch_workspace_bytes(ProjectionBatch in);
cudaError_t record_projection_batch(ProjectionBatch in, ProjectionBatchOutput out, void* workspace,
                                    size_t bytes, cudaStream_t stream);

} // namespace qwen_cuda
