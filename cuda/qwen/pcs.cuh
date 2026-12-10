#pragma once

#include "dense_opening.cuh"

namespace qwen_cuda {

struct LayerPcsSource {
    // Dense source: coefficients point to the trace or weights, and fields
    // is caller-owned device storage of at least live words.
    const int32_t* coefficients{};
    uint64_t* fields{};
    // Selector source: one byte per row; live counts logical field entries.
    const uint8_t* selectors{};
    size_t live{};
    // A registered weight or previous hidden-state commitment may be reused,
    // with fields pointing to its existing canonical source.
    akita_cuda::CommitmentView reused{};
    const akita_cuda::Ext* point{};
    const akita_cuda::Ext* evaluation{};
    const uint8_t* prefix{};
    unsigned prefix_bytes{};
};

struct LayerPcsPlan;

cudaError_t prepare_layer_commitments(LayerPcsPlan** out, const akita_cuda::OpeningLayout& layout,
    const LayerPcsSource* sources, size_t count, bool has_carry, const uint64_t* setup,
    size_t setup_fields, cudaStream_t stream);
cudaError_t record_layer_commitments(const LayerPcsPlan* plan, cudaStream_t stream);

// The caller attaches the model sumcheck transcript and the Akita carry to
// request. This binds the prepared commitment views in admitted root order.
cudaError_t build_layer_opening(akita_cuda::OpeningPlan** out, const LayerPcsPlan* commitments,
    const akita_cuda::OpeningLayout& layout, akita_cuda::OpeningInput request, cudaStream_t stream);

struct StatementSlot {
    size_t offset;
    unsigned source; // index in the admitted root excluding the carry
};

struct LayerBindingPlan;

// The binding words contain the CPU verifier's public frames, padded
// independently to words. Slots may be unaligned within a frame.
cudaError_t prepare_layer_binding(LayerBindingPlan** out, const LayerPcsPlan* commitments,
    const StatementSlot* slots, size_t count, uint64_t* statement, size_t words);

cudaError_t record_layer_binding(const LayerBindingPlan* plan, const uint64_t* preamble,
    size_t preamble_words, akita_cuda::Duplex* transcript, cudaStream_t stream);

void free_layer_binding(LayerBindingPlan* plan);

void free_layer_commitments(LayerPcsPlan* plan);

} // namespace qwen_cuda
