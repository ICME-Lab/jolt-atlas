#pragma once

#include "physical_math.cuh"
#include "sumcheck.cuh"

namespace akita_cuda {

// Public schedule data. The segment descriptors are read only at plan build.
struct PhysicalSchedule {
    const PhysicalSegment* segments{};
    size_t count{}, length{};
    unsigned ring{}, limbs{}, basis_bits{};
    Wide norm_cap{};
};

struct Stage1Schedule {
    size_t live_digits;
    unsigned digit_bits, variables, basis;
    unsigned interstage_work[2]{};  // Work outside the sumcheck rounds
    unsigned norm_merge_work{};
    PhysicalSchedule physical{};
};

// Rebind by updating this device slot before launching the plan. All inputs
// and the output remain device-resident between the kernels.
struct Stage1Source {
    const uint8_t* digits;
    const Ext* equality;
    const Duplex* transcript;
    unsigned equality_low_bits{}; // trailing ring coordinates in transcript order
};

constexpr unsigned stage1_proof_capacity = 32 * (2 + 4 + 5) * 16 + (2 + 8 + 3) * 16 + 3 * 10;

struct Stage1Records {
    RangeRound range[3][32];
    NormRound norm_rounds[32];
    Ext children[2][8];
    Wide norm;
    uint64_t nonces[3];         // Two possible interstage sites, then L2 merge
    Ext point[32];
    Ext range_image, norm_evaluation, final_claim;
    Duplex transcript;
    unsigned success;
    unsigned proof_size;
    uint8_t proof[stage1_proof_capacity];
};

struct Stage1ProofPlan;
cudaError_t build_stage1_proof(Stage1ProofPlan** plan, Stage1Schedule schedule,
                              const Stage1Source* source, Stage1Records* records);
cudaError_t launch_stage1_proof(const Stage1ProofPlan* plan, cudaStream_t stream);
void free_stage1_proof(Stage1ProofPlan* plan);

}  // namespace akita_cuda
