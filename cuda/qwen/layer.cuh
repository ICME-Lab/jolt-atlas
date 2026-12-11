#pragma once

#include "attention-proof.cuh"
#include "forward.cuh"
#include "claims.cuh"
#include "lookup.cuh"
#include "maximum.cuh"
#include "pcs.cuh"
#include "opening_wire.cuh"
#include "relations.cuh"
#include "projection-proof.cuh"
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

cudaError_t record_field_message(Send step, cudaStream_t stream);

template<class Input, class Output> struct Reduction {
    Input input;
    Output output;
};

struct Mark { uint64_t* time; };

using LayerStep = std::variant<Draw, Send, Mark, Reduction<ProductInput, ProductOutput>,
    Reduction<LookupInput, LookupOutput>, Reduction<SelectorInput, SelectorOutput>,
    Reduction<AttentionClaim, AttentionClaimOutput>, Reduction<ScoreBatch, ScoreBatchOutput>,
    Reduction<AttentionDivision, RelationResult>, Reduction<ExponentRelation, RelationResult>, Reduction<SiluRelation, SiluResult>,
    ClaimBases, ClaimWeights, ClaimBatch, ClaimTotal, CheckClaimTotal, MaximumSums, Reduction<DenseOpening, DenseOpeningResult>, Reduction<ProjectionBatch, ProjectionBatchOutput>,
    Reduction<MaximumInput, MaximumOutput>,
    Reduction<ProjectionDigitReduction, ProjectionDigitResult>>;

struct LayerStatement {
    akita_cuda::Duplex* transcript;
    const akita_cuda::Duplex* initial;
    uint64_t* words;
    size_t count;
    const StatementDigest* digests;
    unsigned digest_count;
};

// Standalone v16 wire output. The grouped OpeningInput.previous must point
// to opening_session, and its public preamble begins at the Akita protocol tag.
struct LayerProof {
    const uint64_t* standalone_session_id; // four device words from Spongefish
    akita_cuda::Duplex* opening_session;
    const uint8_t* reductions; // device, ordered model proof bytes
    size_t reduction_bytes;
    uint8_t* bytes; // device, QW18PROF
    size_t capacity;
    akita_cuda::OpeningWireRecords* records;
};

struct LayerTiming {
    uint64_t* device; // start, forward, commit, binding, phase ends, session, PCS, wire
    const unsigned* ends; // host step counts, in increasing order
    unsigned count;
    uint64_t* commits{}; // begin and end timestamps per fresh group
    const size_t* reduction_offsets{}; // host, written prefix at each phase end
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
    LayerProof proof{}; // omit for staged folds and intermediate layer graphs
    unsigned* checkpoints{}; // optional step_count + 1 device words, starting after forward
    LayerTiming timing{};
    const uint8_t* selector_keys{}; // base of the native selector column
    const SelectorWrite* selector_writes{}; // host descriptors
    size_t selector_write_count{};
};

struct LayerPlan;
// Device descriptors, the BLAS handle, the caller-owned arena, and opening
// outlive the plan and all of its launches. Replays that alias the arena
// require stream ordering. Read trace.valid and Akita's wire status before
// accepting or exposing the assembled proof.
size_t layer_workspace_bytes(const LayerInput& input);
size_t layer_step_workspace_bytes(const LayerStep& step);
cudaError_t prepare_layer(LayerPlan** result, const LayerInput& input, void* workspace,
                         size_t bytes, cudaStream_t stream);
cudaError_t launch_layer_model(const LayerPlan* layer, cudaStream_t stream);
cudaError_t launch_layer_opening(const LayerPlan* layer, cudaStream_t stream);
cudaError_t launch_layer(const LayerPlan* layer, cudaStream_t stream);
void free_layer(LayerPlan* layer);

} // namespace qwen_cuda
