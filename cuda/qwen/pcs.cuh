#pragma once

#include "dense_opening.cuh"

#include <vector>

namespace qwen_cuda {

struct LayerGroup {
    akita_cuda::OpeningRootGroup opening; // device data; descriptors supplied by host
    unsigned onehot_lanes; // zero for dense groups
    const int32_t* signed_source{}; // optional native values to encode before committing
};

struct NativeSources {
    const int32_t *input, *weights, *output;
    uint64_t *input_fields, *weight_fields, *output_fields;
    size_t state_count, weight_count;
    const uint8_t* keys; // exact selector rows produced by read_native_digits
    size_t key_count;
};

// Order the input, registered weights, selector shards, and output as required
// by the Akita opening schedule. Claims provide the points and digest prefixes.
cudaError_t bind_native_sources(std::vector<LayerGroup>& groups, const akita_cuda::OpeningLayout& layout,
                                NativeSources source, const akita_cuda::OpeningRootGroup* claims,
                                unsigned count, bool has_carry);

struct LayerPcs;
cudaError_t prepare_layer_pcs(LayerPcs** result, const akita_cuda::OpeningLayout& layout,
                             const LayerGroup* groups, unsigned count, bool has_carry,
                             const uint64_t* matrix, size_t matrix_fields, cudaStream_t stream);
void free_layer_pcs(LayerPcs* plan);
akita_cuda::CommitmentPlan* take_layer_commitment(LayerPcs* plan, unsigned group);
akita_cuda::CommitmentWorkspace layer_commitment_workspace(const LayerPcs* plan);
akita_cuda::CommitmentWorkspace layer_commitment_workspace(const LayerPcs* plan, unsigned group);
cudaError_t record_layer_commitment(const LayerPcs* plan, unsigned group,
                                   akita_cuda::CommitmentWorkspace work, cudaStream_t stream);
struct SelectorCommitment {
    const uint8_t* keys;
    size_t rows, rows_per_block;
    unsigned batch_blocks;
};
SelectorCommitment layer_selector_commitment(const LayerPcs* plan, unsigned group);
cudaError_t record_selector_inner(const LayerPcs* plan, unsigned group, unsigned first, unsigned count,
                                  akita_cuda::CommitmentWorkspace work, cudaStream_t stream);
cudaError_t finish_selector_commitment(const LayerPcs* plan, unsigned group,
                                        akita_cuda::CommitmentWorkspace work, cudaStream_t stream);
cudaError_t build_layer_opening(akita_cuda::OpeningPlan** result, const LayerPcs* plan,
                                const akita_cuda::OpeningLayout& layout,
                                akita_cuda::OpeningInput input, cudaStream_t stream);

struct StatementDigest {
    const uint8_t* prefix;
    const uint64_t* fields;
    size_t field_count, byte_offset;
    unsigned prefix_bytes;
};

// Expose the public commitment payload for the canonical statement and
// verifier artifact. Offset is from the beginning of the model binding.
cudaError_t layer_statement_digest(const LayerPcs* plan, unsigned group, size_t offset,
                                   StatementDigest* result);

// Digest placements are device descriptors emitted by the v16 statement
// encoder. The statement begins as the canonical word envelope with reserved
// digest bytes and remains on device until its last reader.
cudaError_t record_statement(akita_cuda::Duplex* transcript, uint64_t* statement, size_t words,
                            const StatementDigest* placements, unsigned count, cudaStream_t stream);

} // namespace qwen_cuda
