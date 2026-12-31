#pragma once

#include "sumcheck.cuh"

namespace akita_cuda {

struct Stage2Records;
struct ScheduledStage3;

// Ring-side setup projection supplied in sparse row order. Each term adds
// scale * eq(Stage2.point[coefficient_bits..], lane) to its setup row.
// The scale already includes the ring-switch row and alpha powers.
struct SetupWeightTerm {
    uint32_t lane;
    Ext scale;
};

struct Stage3Setup {
    const uint64_t* matrix;        // Device, the full committed base-field prefix
    const Ext* coefficient_weight; // Device, alpha powers in coefficient order
    const uint32_t* row_offsets;   // Device, active_rows + 1 entries
    const SetupWeightTerm* terms;  // Device, indexed by row_offsets
    const uint8_t* slot;           // Host, canonical serialized setup-prefix slot ID
    size_t slot_size;
    unsigned term_count;
    unsigned active_rows;
    unsigned row_bits;
    unsigned coefficient_bits;
    unsigned stage2_coefficient_bits;
    const ScheduledStage3* scheduled{};
};

struct Stage3Round { Ext constant, quadratic; };

// A flat base-field matrix and its byte extent must fit a 64-bit address.
constexpr unsigned stage3_max_rounds = 60;
constexpr unsigned stage3_proof_capacity = (2 * stage3_max_rounds + 2) * sizeof(Ext);

struct Stage3Records {
    Stage3Round rounds[stage3_max_rounds];
    Ext point[stage3_max_rounds];
    Ext input_claim, setup_evaluation;
    Duplex transcript;
    unsigned success, proof_size;
    uint8_t proof[stage3_proof_capacity];
};

struct Stage3Plan;
cudaError_t build_stage3_child(Stage3Plan** plan, Stage3Setup setup, unsigned stage2_variables,
                               const Stage2Records* second, Stage3Records* third,
                               cudaGraph_t* graph);
void free_stage3(Stage3Plan* plan);

}  // namespace akita_cuda
