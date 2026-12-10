#pragma once

#include "attention-proof.cuh"
#include "forward.cuh"
#include "lookup.cuh"
#include "pcs.cuh"
#include "scores.cuh"

#include <variant>

namespace qwen_cuda {

// One v16 Ext2 challenge message, including all coordinates of a vector.
struct Draw {
    akita_cuda::Duplex* transcript;
    Ext* point;
    unsigned count;
    unsigned* valid;
};

cudaError_t record_challenges(Draw step, cudaStream_t stream);

struct Send {
    akita_cuda::Duplex* transcript;
    const Ext* values;
    size_t count;
    uint8_t* proof;
};

template<class Input, class Output> struct Reduction {
    Input input;
    Output output;
};

using LayerStep = std::variant<Draw, Send, Reduction<ProductInput, ProductOutput>,
    Reduction<LookupInput, LookupOutput>, Reduction<SelectorInput, SelectorOutput>,
    Reduction<AttentionClaim, AttentionClaimOutput>, Reduction<ScoreClaim, ScoreClaimOutput>>;

struct LayerStatement {
    akita_cuda::Duplex* transcript;
    const akita_cuda::Duplex* initial;
    uint64_t* words;
    size_t count;
    const StatementDigest* digests;
    unsigned digest_count;
};

struct LayerInput {
    cublasHandle_t blas;
    ForwardShape shape;
    ForwardInput forward;
    ForwardTrace trace;
    const ForwardDigits* digits; // host descriptor
    const LayerPcs* commitments;
    const unsigned* fresh_groups; // host, commitment launch order
    unsigned fresh_count;
    akita_cuda::CommitmentWorkspace commitment_work; // empty aliases the serialized layer arena
    LayerStatement statement;
    const LayerStep* steps; // host, v16 proof-message order
    unsigned step_count;
    const akita_cuda::OpeningPlan* opening;
};

struct LayerPlan;
// Device descriptors, the BLAS handle, the caller-owned arena, and opening
// outlive the plan and all of its launches. Replays that alias the arena
// require stream ordering. Read trace.valid and Akita's wire status before
// accepting or exposing the assembled proof.
size_t layer_workspace_bytes(const LayerInput& input);
cudaError_t prepare_layer(LayerPlan** result, const LayerInput& input, void* workspace,
                         size_t bytes, cudaStream_t stream);
cudaError_t launch_layer(const LayerPlan* layer, cudaStream_t stream);
void free_layer(LayerPlan* layer);

} // namespace qwen_cuda
