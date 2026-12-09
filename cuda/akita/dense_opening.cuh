#pragma once

#include "opening_layout.cuh"

namespace akita_cuda {

// The root is already committed. The shared setup, polynomial and opening
// claim are device allocations. The point has layout.variables coordinates.
// A dense source has 2^layout.variables canonical fp64 coefficients. A
// one-hot source has one byte per 16 logical coefficients, with 0xff empty.
// The public preamble is copied during build.
struct OpeningInput {
    const uint64_t* shared_matrix;
    size_t setup_fields;
    CommitmentView root_commitment;
    const uint64_t* root_polynomial;
    const Ext* root_point;
    const Ext* root_value;
    const uint64_t* preamble;
    unsigned preamble_words;
    bool monomial{};
    // For a one-hot layout, supply logical rows as byte indices here instead.
    const uint8_t* root_indices{};
    // Canonical commitment digest tag and serialized profile, without fields.
    // When supplied, preamble ends immediately before the root digest.
    const uint8_t* digest_prefix{};
    unsigned digest_prefix_bytes{};
    bool profile{};
};

struct OpeningPlan;
// Reports the commitment route selected for a recursive witness.
bool split_recursive_commitment(const OpeningLayout& layout, unsigned level);
cudaError_t prepare_root_commitment(CommitmentPlan** plan, const OpeningLayout& layout,
                                         const uint64_t* shared_matrix, size_t setup_fields,
                                         cudaStream_t stream);
cudaError_t build_opening(OpeningPlan** plan, const OpeningLayout& layout,
                               const OpeningInput& input, cudaStream_t stream);
const AkitaOpeningPlan* opening_graph(const OpeningPlan* plan);
void free_opening(OpeningPlan* plan);

using DenseOpeningInput = OpeningInput;
using DenseOpeningPlan = OpeningPlan;
inline cudaError_t prepare_dense_root_commitment(CommitmentPlan** plan, const OpeningLayout& layout,
                                                 const uint64_t* matrix, size_t fields, cudaStream_t stream) {
    return prepare_root_commitment(plan, layout, matrix, fields, stream);
}
inline cudaError_t build_dense_opening(DenseOpeningPlan** plan, const OpeningLayout& layout,
                                       const DenseOpeningInput& input, cudaStream_t stream) {
    return build_opening(plan, layout, input, stream);
}
inline const AkitaOpeningPlan* dense_opening_graph(const DenseOpeningPlan* plan) {
    return opening_graph(plan);
}
inline void free_dense_opening(DenseOpeningPlan* plan) { free_opening(plan); }

} // namespace akita_cuda
