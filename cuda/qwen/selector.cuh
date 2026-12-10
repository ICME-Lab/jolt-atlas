#pragma once

#include "shout.cuh"

namespace akita_cuda { struct Duplex; }

namespace qwen_cuda {

struct SelectorPart {
    size_t begin, end;
    const Ext* weights;
    const Ext* lanes;
};

struct SelectorInput {
    const uint8_t* keys;
    const Ext* anchor; // lane coordinates first
    const Ext *gamma, *beta, *range_tag;
    const Ext *digit_weights, *address_weights;
    // Host array of parts. The row weights and lane tables are device views.
    const SelectorPart* parts;
    unsigned part_count;
    size_t live, address_begin, address_count;
    size_t digit_end[4];
    unsigned row_variables;
    akita_cuda::Duplex* transcript;
};

struct SelectorOutput {
    uint8_t* proof;
    Ext* point;
    Ext* value;
    Ext* root;
    Ext* hamming;
    unsigned* valid;
};

struct SelectorPlan;
size_t selector_workspace_bytes(SelectorInput input);
size_t selector_proof_bytes(unsigned row_variables);
cudaError_t prepare_selector(SelectorPlan** out, SelectorInput input, SelectorOutput output,
                            void* workspace, size_t bytes);
cudaError_t record_selector(const SelectorPlan* plan, cudaStream_t stream);
void free_selector(SelectorPlan* plan);

} // namespace qwen_cuda
