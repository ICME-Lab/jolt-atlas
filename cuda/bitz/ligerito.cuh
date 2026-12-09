#pragma once

#include "gkr.cuh"

namespace bitz_cuda {

struct LigeritoPlan;

struct LigeritoLevel {
    unsigned folds;
    unsigned log_inverse_rate;
    unsigned queries;
    unsigned query_grind;
    unsigned fold_grind[4];
    unsigned ood;
};

struct LigeritoInputs {
    unsigned log_words;
    const uint32_t* witness; // 128 consecutive bits per word, column-major
    const F128* basis;
    const RingState* ring;
    const F128* initial_codeword;
    const uint8_t* initial_tree; // World BLAKE3 tree, leaves first, 32 bytes per node
    OpeningScratch scratch{};   // optional scratch disjoint from the ring basis and the other inputs
};

struct LigeritoOpening {
    const F128* rows;
    const uint8_t* path;
    const unsigned* path_count;
    unsigned row_count;
    unsigned row_width;
};

struct LigeritoRecords {
    const uint8_t* roots;      // initial root followed by recursive roots
    const F128* sumcheck;      // consecutive (u0,u2) messages
    const F128* ood;
    const F128* residual;      // 32 final evaluations
    const uint64_t* fold_nonces;
    const uint64_t* query_nonces;
    const uint64_t* fold_attempts;
    const uint64_t* query_attempts;
    const ShakeState* shake;
    const unsigned* valid;
    unsigned sumcheck_count;   // number of pairs, not number of F128s
    unsigned ood_count;
    unsigned fold_count;
};

struct CommitmentPlan;

struct CommitmentView {
    const F128* codeword;
    const uint8_t* tree;
    const uint8_t* root;
    const ShakeState* transcript;
    const F128* ood_point; // log_words coordinates for the 100-bit profile
    const F128* ood_value; // the single prover message for that profile
};

// The input is a resident packed witness and the transcript before commitment.
// Keep both live until the last launch completes. The plan owns its output
// buffers, which are overwritten by the next launch and usable by opening.
cudaError_t make_commitment_plan(CommitmentPlan**, const uint32_t* witness, unsigned log_words,
                                 unsigned profile, const ShakeState*, cudaStream_t);
cudaError_t launch_commitment(const CommitmentPlan*, cudaStream_t);
CommitmentView commitment_view(const CommitmentPlan*);
void destroy_commitment(CommitmentPlan*);

// Benchmark setup. Encode an already-resident witness and build World's
// initial BLAKE3 tree. The caller provides the codeword and tree buffers.
cudaError_t prepare_ligerito_commitment(const uint32_t* witness, unsigned log_words,
                                       LigeritoLevel first, F128* codeword, uint8_t* tree,
                                       cudaStream_t stream);

// Ready inputs and the output records must remain alive until stream work
// completes. A new launch overwrites the previous launch's proof records.
cudaError_t make_ligerito_plan(LigeritoPlan**, LigeritoInputs, const LigeritoLevel*, unsigned levels);
cudaError_t launch_ligerito(const LigeritoPlan*, cudaStream_t);
LigeritoRecords ligerito_records(const LigeritoPlan*);
LigeritoOpening ligerito_opening(const LigeritoPlan*, unsigned level);
void destroy_ligerito(LigeritoPlan*);

} // namespace bitz_cuda
