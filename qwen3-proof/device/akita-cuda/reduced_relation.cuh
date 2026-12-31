#pragma once

#include "commitment.cuh"
#include "commitment_handoff.cuh"
#include "fold_response.cuh"
#include "eor.cuh"

namespace akita_cuda {

struct OpeningLevelLayout;
struct Stage2Relation;

// Public matrix windows and GPU results of the singleton evaluation trace.
struct ReducedRelationInput {
    CommitmentMatrix a, b, d;
    const CommitmentMatrix* outer_compression; // host array, in F layer order
    const CommitmentMatrix* opening_compression; // host array, in H layer order
    const FoldTerm* challenges; // accepted ambient A-ring positions
    const Ext* position_weights; // subfield coefficients from the evaluation trace
    const Ext* block_weights;
    const EorRecords* eor;
};

struct ReducedRelationPlan;
cudaError_t prepare_reduced_relation(ReducedRelationPlan** plan, const OpeningLevelLayout& level,
                                     ReducedRelationInput input, cudaStream_t stream);
cudaError_t record_reduced_relation(const ReducedRelationPlan* plan, WitnessBindingRecords* binding, cudaStream_t stream);
void bind_reduced_relation(const ReducedRelationPlan* plan, Stage2Relation& relation);
void free_reduced_relation(ReducedRelationPlan* plan);

} // namespace akita_cuda
