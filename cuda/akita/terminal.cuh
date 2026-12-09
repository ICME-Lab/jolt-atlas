#pragma once

#include "sumcheck.cuh"

namespace akita_cuda {

// Clear TerminalZPayload. Response is centered, in Akita's flat z order.
// The transcript starts after the accepted fold-response nonce and challenges.
struct TerminalInput {
    const int64_t* response;
    const Duplex* transcript;
    unsigned count, rice_low_bits, zigzag_width, max_payload_bytes;
    uint64_t linf_cap;
    Wide l2_sq_cap;
    bool check_l2;
    const unsigned* response_success{};
};

struct TerminalRecords {
    Duplex transcript;
    Wide l2_sq;
    unsigned success, proof_size;
};

struct TerminalPlan;
cudaError_t prepare_terminal(TerminalPlan** plan, TerminalInput input, TerminalRecords* output);
size_t terminal_proof_capacity(const TerminalPlan* plan);
cudaError_t record_terminal(const TerminalPlan* plan, uint8_t* proof, size_t capacity, cudaStream_t stream);
void free_terminal(TerminalPlan* plan);

} // namespace akita_cuda
