#pragma once

#include <cuda_runtime.h>
#include <cstddef>

#include "fp64.cuh"

namespace akita_cuda {

// Spongefish 0.8 overwrite duplex. Positions are in 64-bit words. The caller
// supplies the exact public transcript state before Stage 2 binds its claim.
struct Duplex {
    uint64_t words[25];
    unsigned absorb;
    unsigned squeeze;
};

struct Round {
    Ext constant, quadratic, cubic;
};

struct Stage2Input {
    const uint8_t* digits;       // Akita packed signed digits in witness order
    const Ext* linear_weight;    // Dense R_rel + C_method, padded to 2^variables
    const Ext* equality_point;   // Stage 1 point in Stage 2's physical order
    const Duplex* transcript;
    const Ext* input_claim;
    const Ext* gamma;
    size_t live_digits;
    unsigned digit_bits;
    unsigned variables;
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
