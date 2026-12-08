#pragma once

#include "commitment_handoff.cuh"
#include "fold_prefix.cuh"
#include "witness.cuh"

namespace akita_cuda {

struct RecursiveRingProduct {
    const RingProductPlan* plan;
    const int64_t* centered;
    uint64_t* result;
    uint64_t* negacyclic{};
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
};

struct RecursiveFoldOutput {
    uint8_t* binding_proof;
    size_t binding_capacity;
    WitnessBindingRecords* binding;
    Stage1Records* first;
    Stage2Records* second;
    Stage3Records* third{};
};

struct RecursiveFoldPlan;
// All proof-dependent buffers are device-resident. Public setup descriptors
// are consumed at build time. Retain both input plans through the last replay.
cudaError_t build_recursive_fold(RecursiveFoldPlan** plan, RecursiveFoldInput input, RecursiveFoldOutput output);
cudaError_t launch_recursive_fold(const RecursiveFoldPlan* plan, cudaStream_t stream);
void free_recursive_fold(RecursiveFoldPlan* plan);

} // namespace akita_cuda
