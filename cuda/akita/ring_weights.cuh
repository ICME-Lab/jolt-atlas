#pragma once

#include "commitment_handoff.cuh"

namespace akita_cuda {

// Each scheduled term contributes
// scalar * dynamic_factor * alpha^power * eq(tau1, row).
// An omitted row, or an omitted dynamic factor, supplies the unit factor.
inline constexpr uint32_t unit_weight = UINT32_MAX;

struct RingWeightTerm {
    Ext scalar;
    uint32_t row, power, factor;
};

struct RingWeightTable {
    const uint32_t* offsets; // device CSR with output_count + 1 entries
    const RingWeightTerm* terms;
    const Ext* factors;
    Ext* output;
    unsigned output_count, term_count, factor_count;
};

struct RingWeightPlan;
cudaError_t prepare_ring_weights(RingWeightPlan** plan, const RingWeightTable* tables, unsigned table_count,
                                 unsigned alpha_count, unsigned row_count, unsigned row_bits);
cudaError_t record_ring_weights(const RingWeightPlan* plan, WitnessBindingRecords* binding, cudaStream_t stream);
void free_ring_weights(RingWeightPlan* plan);

} // namespace akita_cuda
