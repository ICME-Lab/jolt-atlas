#pragma once

#include "commitment.cuh"
#include "opening.cuh"

namespace akita_cuda {

struct WitnessBindingSchedule {
    // A-only terminal successor. The last A block is hashed on device.
    unsigned terminal_tail_fields{};
    // Predecessor ring-switch challenges, independent of the successor payload.
    unsigned alpha_work{}, tau0_work{}, tau1_work{};
    unsigned tau0_count{}, tau1_count{};
    unsigned equality_low_bits{};
};

struct WitnessBindingRecords {
    Stage1Source source; // nonterminal: packed witness, tau0, and live checkpoint
    Duplex transcript;
    Ext alpha, tau0[32], tau1[32];
    uint64_t nonces[3];
    unsigned success;
    size_t proof_bytes;
};

struct WitnessBindingPlan;
cudaError_t prepare_witness_binding(WitnessBindingPlan** plan, CommitmentPlan* commitment,
                                    WitnessBindingSchedule schedule);
size_t witness_binding_capacity(const WitnessBindingPlan* plan);
WitnessBindingSchedule witness_binding_schedule(const WitnessBindingPlan* plan);
unsigned witness_binding_digit_bits(const WitnessBindingPlan* plan);

// The commitment, its proof message, and its ring-switch transcript are
// produced on the stream. The caller owns the device proof and record buffers.
cudaError_t record_witness_binding(const WitnessBindingPlan* plan, const uint8_t* device_witness,
                                   size_t digits, const Duplex* transcript, uint8_t* proof,
                                   size_t capacity, WitnessBindingRecords* records,
                                   cudaStream_t stream, uint64_t* commitment_time = nullptr);
void free_witness_binding(WitnessBindingPlan* plan);

struct RingRhsRow {
    size_t offset;       // canonical flat RHS coefficient offset
    unsigned width;
    bool must_be_zero;   // coefficient-packing consistency rows
    const uint64_t* source{}; // optional direct view of a complete native row
};

// Evaluate the heterogeneous RHS at the sampled (tau1, alpha). Caller
// supplies schedule-derived device rows and two device work arrays sized
// max_width and row_count. Result can be Stage2Relation::relation_claim.
cudaError_t record_ring_rhs_claim(WitnessBindingRecords* binding, unsigned tau1_count,
                                 const uint64_t* rhs, size_t rhs_coefficients,
                                 const RingRhsRow* rows, unsigned row_count,
                                 unsigned max_width, Ext* powers, Ext* partials,
                                 Ext* claim, cudaStream_t stream);

} // namespace akita_cuda
