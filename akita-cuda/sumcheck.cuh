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
    unsigned indirect_digits{}; // Internal bridge: digits points to a device pointer slot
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

// One canonical Stage 1 product substage, or its batched range leaf.
// The surrounding protocol binds the returned claims and draws the separate
// interstage challenge before launching the next substage.
struct Stage1TreeInput {
    Stage1Input witness;
    const Ext* claim;
    const Ext* class_nodes;      // Product only, class-major rows of `lanes` elements
    const Ext* parent_weights;   // Product only, one per group of `arity` children
    const Ext* leaf_polynomial;  // Leaf only, low coefficient first
    unsigned lanes;
    unsigned arity;             // Two or four for a product, zero for the leaf
    const Ext* norm_response{}; // Direct physical L2 only, zero past its explicit prefix
    size_t norm_response_len{};
    const Ext* norm_range_claim{};
    const Ext* norm_merge{};
    unsigned indirect_norm{}; // Internal bridge: norm_response points to a device pointer slot
};

struct NormRound { Ext terms[5]; };   // Constant and coefficients of degrees two through five

struct Stage1TreeOutput {
    RangeRound* messages;
    Ext* challenges;
    Ext* terminal;              // Product child evaluations, or one range-image evaluation
    Ext* claim;
    Duplex* transcript;
    unsigned* success;
    NormRound* norm_messages{};
    Ext* norm_evaluation{};
};

struct Stage1TreePlan;
cudaError_t build_stage1_tree(Stage1TreePlan** plan, Stage1TreeInput input, Stage1TreeOutput output);
cudaError_t launch_stage1_tree(const Stage1TreePlan* plan, cudaStream_t stream);
void free_stage1_tree(Stage1TreePlan* plan);

struct Round {
    Ext constant, quadratic, cubic;
};

struct SparseWeight {
    Ext linear, binary;        // Binary coefficient already includes its batch scalar
};

struct TraceTerm {
    uint32_t source_lane;
    Ext factor;
};

struct TraceWeights {
    const Ext* sources{};       // Device source rows, coefficient coordinate contiguous
    const uint32_t* offsets{};  // Device CSR lane offsets, live_lanes + 1 entries
    const TraceTerm* terms{};   // Device contributions in each physical lane
    unsigned source_lanes{};
    unsigned live_lanes{};
    unsigned coefficient_bits{};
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
    unsigned indirect_digits{}; // Internal bridge: digits points to a device pointer slot
    const uint32_t* sparse_indices{};   // Host, sorted and unique. Read only while building.
    const SparseWeight* sparse_weights{};  // Device, in that same order
    size_t sparse_count{};
    TraceWeights trace{};      // Opening and optional rank-one response-norm terms
    size_t linear_weight_live{}; // Zero selects the full Boolean domain
    const uint8_t* sparse_identity{}; // Optional host SHA3-256 of ordered little-endian indices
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

// Synchronous prover bridge. The witness stays on the device across calls.
struct HostResult {
    Ext coefficients[32][5];
    Ext challenges[32];
    Ext terminal[8];
    Ext claim;
    Ext norm;
    Duplex checkpoint;
    unsigned success;
};

extern "C" unsigned akita_cuda_upload_witness(const uint8_t* input, size_t bytes, void** device);
extern "C" void akita_cuda_free_witness(void* device);
struct PhysicalSegment {
    size_t response_offset, length, witness_offset;
};

extern "C" unsigned akita_cuda_prepare_physical(const uint8_t* digits, size_t live, unsigned digit_bits,
    const PhysicalSegment* segments, size_t segment_count, size_t response_len, unsigned ring,
    unsigned limbs, unsigned basis_bits, Ext** response, uint64_t norm[2]);
extern "C" void akita_cuda_free_physical(Ext* response);
extern "C" unsigned akita_cuda_grind(const Duplex* input, unsigned bits, uint64_t* nonce, Duplex* result);
extern "C" unsigned akita_cuda_stage1(const Stage1TreeInput* input, HostResult* result);
extern "C" unsigned akita_cuda_stage2(const Stage2Input* input, size_t trace_terms, HostResult* result);

}  // namespace akita_cuda
