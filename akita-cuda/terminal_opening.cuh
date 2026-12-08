#pragma once

#include "eor.cuh"
#include "fold_search.cuh"
#include "opening_wire.cuh"
#include "terminal.cuh"

namespace akita_cuda {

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
                                    cudaGraph_t graph, cudaGraphNode_t before, cudaGraphNode_t* after);
// In protocol order: EOR, E prefix/digest, response and PoW nonces, and Z payload.
const OpeningFragment* terminal_opening_fragments(const TerminalOpeningPlan* plan);
constexpr unsigned terminal_opening_fragment_count = 4;
void free_terminal_opening(TerminalOpeningPlan* plan);

} // namespace akita_cuda
