#pragma once

#include "opening.cuh"
#include "opening_timing.cuh"
#include "stage3.cuh"

namespace akita_cuda {

struct Stage2Schedule {
    bool compressed{};
    unsigned l2_virtual_work{}, compression_work{}, batch_work{};
    unsigned coefficient_bits{};
};

// The ring-side relation inputs are device-resident, except for the
// schedule-fixed sparse support indices, read when building the graph.
struct Stage2Relation {
    const Ext* relation_claim;
    const Ext* opening_claim;
    const Ext* linear_weight{};
    size_t linear_weight_live{};
    const Ext* coefficients{};
    const Ext* lanes{};
    TraceWeights trace{};
    const uint32_t* sparse_indices{};
    size_t sparse_count{};
    const Ext* sparse_linear{};
    const uint8_t* binary_support{};
};

constexpr unsigned stage2_proof_capacity = 3 * 10 + (32 * 3 + 1) * 16;

struct Stage2Records {
    Round rounds[32];
    Ext point[32];
    Ext witness_evaluation, final_claim;
    Duplex transcript;
    unsigned success, proof_size;
    uint8_t proof[stage2_proof_capacity];
};

// Optional timing events recorded by graph nodes at stage boundaries.
struct FoldPrefixEvents {
    cudaEvent_t begin, after_first, after_second, after_third;
};

struct FoldPrefixPlan;
cudaError_t build_fold_prefix(FoldPrefixPlan** result, Stage1Schedule stage1, Stage2Schedule stage2,
                              const Stage1Source* source, Stage2Relation relation,
                              Stage1Records* first, Stage2Records* second,
                              const Stage3Setup* setup = nullptr, Stage3Records* third = nullptr,
                              const FoldPrefixEvents* events = nullptr);
// Same schedule with the graph returned for embedding in a larger CUDA graph.
// The caller owns the graph and the plan, and retains both through instantiation.
cudaError_t build_fold_prefix_child(FoldPrefixPlan** result, Stage1Schedule stage1, Stage2Schedule stage2,
                                    const Stage1Source* source, Stage2Relation relation,
                                    Stage1Records* first, Stage2Records* second,
                                    const Stage3Setup* setup, Stage3Records* third, cudaGraph_t* graph, FoldPrefixTiming* timing = nullptr);
// Replays share device scratch. Order launches of a plan on one stream or
// through events, and keep the input/output device addresses live until done.
cudaError_t launch_fold_prefix(const FoldPrefixPlan* plan, cudaStream_t stream);
void free_fold_prefix(FoldPrefixPlan* plan);

}  // namespace akita_cuda
