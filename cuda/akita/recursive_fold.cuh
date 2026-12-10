#pragma once

#include "commitment_handoff.cuh"
#include "coefficient_packing.cuh"
#include "inner_quotient.cuh"
#include "fold_prefix.cuh"
#include "witness.cuh"
#include "ring_weights.cuh"
#include "reduced_relation.cuh"
#include "lifted_relation.cuh"

namespace akita_cuda {

struct RecursiveRingProduct {
    const RingProductPlan* plan;
    const int64_t* centered;
    uint64_t* result;
    uint64_t* negacyclic{};
};

struct RecursiveInnerProduct {
    const InnerQuotientPlan* plan;
    const uint64_t* image;
    const FoldTerm* terms;
    const int64_t* response;
    uint64_t* quotient;
};

struct RecursivePackingProduct {
    const PackingPlan* plan;
    const FoldTerm* terms;
    unsigned weight;
    uint64_t* reduced;
    uint64_t* quotient;
};

struct RecursiveFoldInput {
    const WitnessPlan* witness;
    const WitnessBindingPlan* binding;
    const Duplex* transcript;
    const uint64_t* rhs;
    const RingRhsRow* rhs_rows;
    size_t rhs_coefficients;
    unsigned rhs_row_count, rhs_max_width;
    Stage1Schedule stage1;
    Stage2Schedule stage2;
    Stage2Relation relation; // relation_claim is computed here, remaining weights are inputs
    const Stage3Setup* setup{};
    const RecursiveRingProduct* products{}; // host descriptors, recorded before witness packing
    unsigned product_count{};
    const unsigned* prior_success{}; // e.g. FoldSearchRecords::success
    const RingWeightPlan* weight_plan{};
    const RecursivePackingProduct* packing_products{};
    unsigned packing_count{};
    const RecursiveInnerProduct* inner_products{};
    unsigned inner_count{};
    const ReducedRelationPlan* reduced{};
    const LiftedRelationPlan* lifted_relation{};
};

struct RecursiveFoldOutput {
    uint8_t* binding_proof;
    size_t binding_capacity;
    WitnessBindingRecords* binding;
    Stage1Records* first;
    Stage2Records* second;
    Stage3Records* third{};
    uint8_t* next_witness{}; // optional caller-owned device span
    size_t next_witness_capacity{};
};

struct RecursiveFoldPlan;
// All proof-dependent buffers are device-resident. Public setup descriptors
// are consumed at build time. Retain both input plans through the last replay.
cudaError_t build_recursive_fold(RecursiveFoldPlan** plan, RecursiveFoldInput input, RecursiveFoldOutput output);
cudaError_t append_recursive_fold(RecursiveFoldPlan** plan, cudaGraph_t graph, cudaGraphNode_t before,
                                   cudaGraphNode_t* after, RecursiveFoldInput input, RecursiveFoldOutput output,
                                   RecursiveFoldTiming* timing = nullptr);
const uint8_t* recursive_witness(const RecursiveFoldPlan* plan);
cudaError_t launch_recursive_fold(const RecursiveFoldPlan* plan, cudaStream_t stream);
void free_recursive_fold(RecursiveFoldPlan* plan);

} // namespace akita_cuda
