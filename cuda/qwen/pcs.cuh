#pragma once

#include "dense_opening.cuh"

namespace qwen_cuda {

struct LayerGroup {
    akita_cuda::OpeningRootGroup opening; // device data; descriptors supplied by host
    unsigned onehot_lanes; // zero for dense groups
};

struct LayerPcs;
cudaError_t prepare_layer_pcs(LayerPcs** result, const akita_cuda::OpeningLayout& layout,
                             const LayerGroup* groups, unsigned count, bool has_carry,
                             const uint64_t* matrix, size_t matrix_fields, cudaStream_t stream);
void free_layer_pcs(LayerPcs* plan);
akita_cuda::CommitmentWorkspace layer_commitment_workspace(const LayerPcs* plan);
cudaError_t record_layer_commitment(const LayerPcs* plan, unsigned group,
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
