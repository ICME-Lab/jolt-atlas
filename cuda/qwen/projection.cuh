#pragma once

#include "round.cuh"

namespace qwen_cuda {

struct MatrixView {
    const int32_t* integers{};
    const uint8_t* digits{};
    const uint64_t* fields{};
    unsigned rows, columns;
    size_t row_stride, column_stride;
};

// Apply the Boolean Lagrange weights on one axis before the contraction
// sumcheck. Output lanes beyond matrix.columns are public zero padding.
size_t projection_scratch(MatrixView matrix);
size_t lagrange_scratch(unsigned variables);
cudaError_t record_lagrange(const Ext* point, unsigned variables, size_t live, Ext* workspace,
                             Ext* output, cudaStream_t stream);
cudaError_t record_project_axis(MatrixView matrix, const Ext* row_weights,
    Ext* partial, Ext* output, size_t output_columns, cudaStream_t stream);

} // namespace qwen_cuda

namespace akita_cuda { struct Duplex; }

namespace qwen_cuda {

struct ProjectionMatrix {
    MatrixView activations, weights, rounded, residual;
    MatrixView remainder[3];
};

struct ProjectionProof {
    akita_cuda::Duplex* transcript;
    uint8_t* proof;
    Ext *token_point, *output_point, *inner_point;
    Ext *result_evaluations, *factor_evaluations;
    unsigned* valid;
};

struct ProjectionPlan;

// One v16 Q10 projection batch with a common padded contraction dimension.
size_t projection_proof_bytes(const ProjectionMatrix* matrices, unsigned count);
cudaError_t prepare_projection(ProjectionPlan** out, const ProjectionMatrix* matrices,
                                unsigned count, ProjectionProof output);
cudaError_t record_projection(const ProjectionPlan* plan, cudaStream_t stream);
void free_projection(ProjectionPlan* plan);

} // namespace qwen_cuda
