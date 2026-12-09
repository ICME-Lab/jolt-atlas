#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace akita_cuda {

struct FoldTerm {
    uint16_t position;
    int16_t coefficient;
};

struct FoldResponseInput {
    // Physical A-ring order. Packed coefficients use packed_bits when set.
    // Canonical or multi-plane packed coefficients are decomposed for A.
    const void* source;
    size_t live_coefficients;
    const uint32_t* term_offsets; // blocks + 1 device entries
    const FoldTerm* terms;        // one sparse challenge per A block
    unsigned term_count, blocks, positions, degree;
    unsigned digit_planes, digit_bits;
    bool packed;
    // A one-plane tensor source keeps its centered coefficient verbatim.
    bool centered_single{};
    unsigned packed_bits{};
    unsigned onehot_k{};
    unsigned onehot_shift{}; // certified challenge step; zero uses generic sparse scatter
};

struct FoldResponsePlan;
cudaError_t prepare_fold_response(FoldResponsePlan** plan, FoldResponseInput input);
// Responses are stored in [position][digit plane][coefficient] order.
size_t fold_response_coefficients(const FoldResponsePlan* plan);
cudaError_t record_fold_response(const FoldResponsePlan* plan, int64_t* response,
                                 unsigned* success, cudaStream_t stream,
                                 const unsigned* challenge_success = nullptr);
void free_fold_response(FoldResponsePlan* plan);

} // namespace akita_cuda
