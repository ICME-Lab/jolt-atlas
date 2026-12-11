#pragma once
#include "attention.cuh"

namespace qwen_cuda {

struct ProjectionShape {
    unsigned rows, input, output, tile_rows;
    unsigned input_bits, input_limbs, weight_bits, weight_limbs, output_bits;
    unsigned shift{10};
};

struct ProjectionOutput {
    int32_t* values;
    const int32_t* residual;
    Digits remainder, quotient;
    unsigned* valid;
};

size_t projection_weight_bytes(ProjectionShape shape);
size_t projection_workspace_bytes(ProjectionShape shape);
cudaError_t record_projection_weights(ProjectionShape shape, const int32_t* weights, int8_t* packed,
                                      unsigned* valid, cudaStream_t stream);
cublasStatus_t record_projection(cublasHandle_t handle, cudaStream_t stream, ProjectionShape shape,
                                const int32_t* input, const int8_t* packed, ProjectionOutput output,
                                void* workspace, size_t bytes, bool pack_input);

} // namespace qwen_cuda
