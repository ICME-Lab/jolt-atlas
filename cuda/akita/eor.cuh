#pragma once

#include "sumcheck.cuh"

namespace akita_cuda {

// Clear singleton Ext2 extension-opening reduction. The logical point and
// packed signed witness are in Akita's little-endian Boolean table order.
struct EorInput {
    const uint8_t* digits;
    const Ext* point;
    const Ext* opening;
    const Duplex* transcript;
    size_t live_digits;
    unsigned digit_bits, variables, ring_bits, point_work;
    const unsigned* prior_success{};
};

constexpr unsigned eor_proof_capacity = 32 + 10 + 31 * 32 + 16;

struct EorRecords {
    Ext partials[2], eta, input_claim, final_claim, factor, packed_evaluation;
    Ext point[32]; // reduced point with the subfield zero coordinate inserted
    Duplex transcript;
    uint64_t nonce;
    unsigned success, proof_size;
    uint8_t proof[eor_proof_capacity];
};

struct EorPlan;
cudaError_t prepare_eor(EorPlan** plan, EorInput input, EorRecords* output);
// Enqueue on an ordinary stream or capture into the opening graph.
cudaError_t record_eor(const EorPlan* plan, cudaStream_t stream);
void free_eor(EorPlan* plan);

} // namespace akita_cuda
