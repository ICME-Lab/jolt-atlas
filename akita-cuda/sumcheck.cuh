#pragma once

#include <cuda_runtime.h>
#include <cstddef>

#include "fp64.cuh"

namespace akita_cuda {

// Spongefish 0.8 overwrite duplex. Positions are in 64-bit words. The caller
// supplies the exact public transcript state before the stage binds its claim.
struct Duplex {
    uint64_t words[25];
    unsigned absorb;
    unsigned squeeze;
};

struct RangeRound {
    Ext terms[4];              // q1 through q2 or q4, according to the basis
};

struct Stage1Input {
    const uint8_t* digits;      // Akita packed signed digits in witness order
    const Ext* equality_point;  // In increasing physical-address-bit order
    const Duplex* transcript;
    size_t live_digits;
    unsigned digit_bits;
    unsigned variables;
    unsigned basis;             // Direct range leaf, basis 4 or 8
};

struct Stage1Output {
    RangeRound* messages;
    Ext* challenges;
    Ext* range_image_evaluation;
    Ext* output_claim;
    Duplex* transcript;
    unsigned* success;
};

struct Stage1Plan;
cudaError_t build_stage1(Stage1Plan** plan, Stage1Input input, Stage1Output output);
cudaError_t launch_stage1(const Stage1Plan* plan, cudaStream_t stream);
void free_stage1(Stage1Plan* plan);

struct Round {
    Ext constant, quadratic, cubic;
};

struct SparseWeight {
    Ext linear, binary;        // Binary coefficient already includes its batch scalar
};

struct Stage2Input {
    const uint8_t* digits;       // Akita packed signed digits in witness order
    const Ext* linear_weight;    // Optional dense linear component, padded to 2^variables
    const Ext* equality_point;   // Stage 1 point in Stage 2's physical order
    const Duplex* transcript;
    const Ext* input_claim;
    const Ext* gamma;
    size_t live_digits;
    unsigned digit_bits;
    unsigned variables;
    const Ext* coefficients{};  // Optional low-coordinate relation factor
    const Ext* lanes{};         // Optional high-coordinate relation factor
    unsigned coefficient_bits{};
    const uint32_t* sparse_indices{};   // Host, sorted and unique. Read only while building.
    const SparseWeight* sparse_weights{};  // Device, in that same order
    size_t sparse_count{};
};

struct Stage2Output {
    Round* messages;
    Ext* challenges;
    Ext* witness_evaluation;
    Ext* output_claim;
    Duplex* transcript;
    unsigned* success;          // Set only after the final claim check
};

// Device buffers and their addresses must remain live across graph replays.
// Release the plan after its final launch has completed.
struct Stage2Plan;
cudaError_t build_stage2(Stage2Plan** plan, Stage2Input input, Stage2Output output);
cudaError_t launch_stage2(const Stage2Plan* plan, cudaStream_t stream);
void free_stage2(Stage2Plan* plan);

}  // namespace akita_cuda
