#pragma once

#include "fold_response.cuh"
#include "sumcheck.cuh"

namespace akita_cuda {

// Public Akita schedule values. A nonzero threshold selects the exact D64
// or D128 roots by default. Explicit roots are device entries indexed
// [position][frequency].
struct SparseStream {
    unsigned degree, ambient_degree, pm1, pm2, count, candidates, candidate_bits;
    const int64_t* cosines{}; // device entries
    const int64_t* sines{};
    uint64_t root_error{}, norm_threshold{};
    unsigned root_scale_bits{};
};

struct ResponseBounds {
    uint64_t negative, positive;
    Wide l2_sq_cap; // sum over this group's response slices
    bool check_l2;
    unsigned rice_low_bits{}, rice_width{}, rice_payload_bytes{};
};

struct FoldSearchResponse {
    FoldResponseInput input; // terms, term_offsets and term_count are supplied by the search
    unsigned first_challenge;
    int64_t* output;
};

struct FoldSearchGroup {
    SparseStream stream;
    FoldTerm* challenges; // count * (pm1 + pm2), in transcript order, on device
    const FoldSearchResponse* responses;
    unsigned response_count;
    ResponseBounds bounds;
};

struct FoldSearchRecords {
    Duplex transcript;
    uint64_t work_nonce, search_start_ns, search_elapsed_ns;
    unsigned nonce, proof_size, success;
    unsigned trial_ok, work_ok, trials;
};

struct FoldSearchPlan;
// The caller supplies exactly the scheduled groups in transcript order.
// Keep each certified root table and each device input alive through replay.
// Outputs are valid on success. Use the same stream for consumers or order
// streams by a dependency. The proof buffer holds 12 bytes for two nonce atoms.
cudaError_t build_fold_search(FoldSearchPlan** plan, const Duplex* transcript, unsigned work_bits,
                              unsigned grind_blocks, const FoldSearchGroup* groups, unsigned group_count,
                              FoldSearchRecords* records, uint8_t* proof,
                              const unsigned* prior_success = nullptr);
// Append to a containing graph. Keep the plan alive until that graph is destroyed.
cudaError_t append_fold_search(FoldSearchPlan** plan, cudaGraph_t graph, cudaGraphNode_t before,
                               cudaGraphNode_t* after, const Duplex* transcript, unsigned work_bits,
                               unsigned grind_blocks, const FoldSearchGroup* groups, unsigned group_count,
                               FoldSearchRecords* records, uint8_t* proof, const unsigned* prior_success);
cudaError_t launch_fold_search(const FoldSearchPlan* plan, cudaStream_t stream);
void free_fold_search(FoldSearchPlan* plan);

} // namespace akita_cuda
