#pragma once

#include "opening_layout.cuh"

namespace akita_cuda {

// The root is already committed. The shared setup, polynomial and opening
// claim are device allocations. The polynomial has 2^layout.variables
// coefficients and the point has layout.variables coordinates.
// The public preamble is copied during build.
struct DenseOpeningInput {
    const uint64_t* shared_matrix;
    size_t setup_fields;
    CommitmentView root_commitment;
    const uint64_t* root_polynomial;
    const Ext* root_point;
    const Ext* root_value;
    const uint64_t* preamble;
    unsigned preamble_words;
    bool monomial{};
};

struct DenseOpeningPlan;
cudaError_t prepare_dense_root_commitment(CommitmentPlan** plan, const OpeningLayout& layout,
                                         const uint64_t* shared_matrix, size_t setup_fields,
                                         cudaStream_t stream);
cudaError_t build_dense_opening(DenseOpeningPlan** plan, const OpeningLayout& layout,
                               const DenseOpeningInput& input, cudaStream_t stream);
const AkitaOpeningPlan* dense_opening_graph(const DenseOpeningPlan* plan);
void free_dense_opening(DenseOpeningPlan* plan);

} // namespace akita_cuda
