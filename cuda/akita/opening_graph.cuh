#pragma once

#include "recursive_fold.cuh"
#include "terminal_opening.cuh"

namespace akita_cuda {

// One nonterminal level in Akita's admitted schedule, in proof order.
// Preparation binds the claims before opening_material consumes the digits.
// Preparation proof fragments precede the payload. All message and witness
// buffers are device buffers.
struct OpeningLevel {
    cudaGraph_t preparation{};
    const OpeningFragment* preparation_proof{};
    unsigned preparation_count{};
    const unsigned* preparation_success{};
    const Duplex* transcript{};
    const uint64_t* opening_payload{};
    size_t payload_fields{};
    const FoldSearchGroup* groups{};
    unsigned group_count{}, fold_work{}, grind_blocks{};
    Ext* row_coefficients{}; // EvaluationBatch output, after publishing the payload
    unsigned row_count{}, row_work{};
    RecursiveFoldInput fold{};
    RecursiveFoldOutput output{};
    cudaGraph_t opening_material{};
};

struct AkitaOpeningPlan;
// Launch on preparation_stream or after its uploads have completed. Retain
// the caller's public descriptors and device buffers through replay.
cudaError_t build_opening_graph(AkitaOpeningPlan** plan, const OpeningLevel* levels, unsigned level_count,
                                TerminalOpeningInput terminal, cudaStream_t preparation_stream, bool profile = false);
cudaError_t launch_opening_graph(const AkitaOpeningPlan* plan, cudaStream_t stream);
const uint8_t* opening_bytes(const AkitaOpeningPlan* plan);
const OpeningWireRecords* opening_records(const AkitaOpeningPlan* plan);
size_t opening_capacity(const AkitaOpeningPlan* plan);

struct OpeningLevelStatus {
    unsigned payload, fold_search, binding, stage1, stage2, stage3;
    bool has_stage3;
    unsigned fold_trials;
    uint64_t fold_search_ns;
};
// A diagnostic read after replay has finished.
cudaError_t read_opening_level_status(const AkitaOpeningPlan* plan, unsigned level, OpeningLevelStatus& status);
// Read after a successful profiled replay. Count must match the schedule.
cudaError_t read_opening_timing(const AkitaOpeningPlan*, OpeningLevelTiming* levels,
                                unsigned count, OpeningTailTiming& tail);
void free_opening_graph(AkitaOpeningPlan* plan);

} // namespace akita_cuda
