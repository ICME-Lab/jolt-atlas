#pragma once

#include "eor.cuh"
#include "fold_search.cuh"
#include "opening_wire.cuh"
#include "opening_timing.cuh"
#include "terminal.cuh"

namespace akita_cuda {

// Materialize the native E rows of a clear singleton Ext2 evaluation trace
// after EOR. The same physical ring table feeds the accepted response.
// Buffer extents are in coefficients: physical rounds the logical witness up
// to one A ring, folded has blocks * degree, and weights has positions entries.
struct EvaluationTraceRows {
    EorInput input;
    const EorRecords* eor;
    size_t physical_count;
    unsigned degree, positions, blocks;
    uint64_t* physical;
    uint64_t* folded;
    Ext* weights;
    Ext* block_weights{}; // optional, blocks entries
    Duplex* checkpoint{}; // optional, after absorbing the public EOR point
};

cudaError_t record_evaluation_trace(const EvaluationTraceRows& trace, cudaStream_t stream);
cudaError_t record_evaluation_trace_digits(const EvaluationTraceRows& trace, unsigned d_degree,
                                            unsigned planes, unsigned bits, int8_t* output, cudaStream_t stream);

// Clear, singleton fp64 Ext2 suffix, after the predecessor's final sumcheck.
// The witness is in logical packed-digit order. This plan performs the
// terminal ring-subfield projection and retains the exact Akita message order.
struct TerminalOpeningInput {
    EorInput opening;
    SparseStream stream;
    ResponseBounds bounds;
    unsigned positions, blocks;
    unsigned inner_digit_planes, inner_digit_bits;
    unsigned fold_work, grind_blocks;
};

struct TerminalOpeningPlan;
cudaError_t append_terminal_opening(TerminalOpeningPlan** plan, TerminalOpeningInput input,
                                    cudaGraph_t graph, cudaGraphNode_t before, cudaGraphNode_t* after,
                                    OpeningTailTiming* timing = nullptr);
// In protocol order: EOR, E prefix/digest, response and PoW nonces, and Z payload.
const OpeningFragment* terminal_opening_fragments(const TerminalOpeningPlan* plan);
constexpr unsigned terminal_opening_fragment_count = 4;
void free_terminal_opening(TerminalOpeningPlan* plan);

} // namespace akita_cuda
