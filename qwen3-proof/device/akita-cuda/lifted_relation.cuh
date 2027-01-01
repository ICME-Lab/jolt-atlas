#pragma once

#include "commitment_handoff.cuh"
#include "coefficient_packing.cuh"
#include "fold_response.cuh"
#include "fold_prefix.cuh"

namespace akita_cuda {

struct OpeningLevelLayout;

struct LiftedGroupInput {
    CommitmentMatrix a, b, d;   // D is the window for this group, with its own row stride
    const FoldTerm* challenges; // device terms in ambient A-ring order
    const PackingPlan* packing; // recorded before the witness-binding graph
    const CommitmentMatrix* compression; // host array in F layer order
};

struct LiftedRelationInput {
    const Ext* openings;      // one scalar opening per group
    const Ext* coefficients;  // EvaluationBatch output, in group order
    Ext* lanes;               // padded Stage 2 relation lanes
    size_t lane_count;
    const LiftedGroupInput* groups; // static host descriptors, in group order
    const CommitmentMatrix* opening_compression; // host array in H layer order
};

struct LiftedRelationPlan;
cudaError_t prepare_lifted_relation(LiftedRelationPlan** plan, const OpeningLevelLayout& level,
                                    LiftedRelationInput input, cudaStream_t stream);
void bind_lifted_relation(const LiftedRelationPlan* plan, Stage2Relation& relation);
cudaError_t record_lifted_relation(const LiftedRelationPlan* plan, const WitnessBindingRecords* binding,
                                   cudaStream_t stream);
void free_lifted_relation(LiftedRelationPlan* plan);

} // namespace akita_cuda
