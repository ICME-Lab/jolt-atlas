#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include "vendor/flock/f128.cuh"

namespace bitz_cuda {

struct ShakeState {
    u64 absorbing[25];
    u64 reader[25];
    uint32_t offset;
    uint32_t read;
};

struct GkrState {
    ShakeState shake;
    F128 point[35];
    F128 next[35];
    F128 equality;
    F128 leaf;
};

struct alignas(16) Integer128 {
    u64 lo, hi;
};

struct ColumnFold {
    const Integer128* row_exponents; // canonical integer lifts, one per row
    const F128* powers; // 16 by 256: powers[256 * i + d] = g^(d * 256^i)
    const ShakeState* transcript; // opening statement already absorbed
    Integer128* sums; // one 16-byte proof record per column, little endian
    F128* row_images;
    GkrState* prefix;
};

struct Inputs {
    const uint32_t* bits;  // column-major, bit i % 32 in word i / 32
    const F128* row_images;
    const GkrState* prefix;  // transcript after sampling the column point, low coordinate first
    const uint32_t* packed = nullptr; // optional prepacked table from pack(), count / 32 words
    ColumnFold columns{}; // when enabled, columns writes row_images and prefix
};

struct GkrTiming {
    u64 shake_ns;
    u64 finish_reduce_ns;
    u64 tail_arithmetic_ns;
    u64 column_hash_start_ns;
    u64 column_hash_end_ns;
    u64 tree_ready_ns;
};

struct PostState {
    ShakeState shake;
    F128 point[35]; // low row coordinates first, then column coordinates
    F128 running;
    F128 evaluation;
    unsigned valid;
};

struct PostTiming {
    u64 start_ns;
    u64 digest_done_ns;
    u64 round_done_ns[35];
    u64 projection_done_ns;
    u64 rows_done_ns;
    u64 columns_ready_ns;
    u64 finish_ns;
    u64 ring_done_ns;
};

struct PostSumcheck {
    // Exact World encodings of the inner-product label, root, PCS and both
    // factor lengths. The graph appends the digest, target and sumcheck label.
    const uint8_t* statement;
    uint64_t statement_bytes;
    PostState* state;
    F128* messages; // 2 * (row_log + column_log) coefficients, then evaluation
    PostTiming* timing = nullptr;
};

struct RingState {
    ShakeState shake;
    F128 batching_point[7];
    F128 ood_coefficient;
    F128 target;
    unsigned valid;
};

struct RingSwitch {
    // World MLE statement through the point length. The graph appends the
    // point and evaluation, then emits 128 claims and samples its challenges.
    const uint8_t* statement;
    uint64_t statement_bytes;
    const F128* ood_point; // Optional. Suffix coordinates of the initial OOD claim.
    const F128* ood_value; // Both OOD pointers must be provided together.
    RingState* state;
    F128* claims; // 128 World proof records in bit order
    bool defer_basis = false;
};

// Device pointers, valid until the plan is replayed or destroyed.
struct RingBasisFactors {
    const F128* row;
    const F128* column;
    const F128* table;
    const F128* ood_low;
    const F128* ood_high;
    uint64_t count;
    unsigned row_log;
    unsigned ood_log;
};

struct Outputs {
    GkrState* state;
    F128* messages;  // two field elements per round and per layer close
    F128* row_weights;
    F128* column_weights;
    F128* target;
    GkrTiming* timing = nullptr; // optional, diagnostic launches only
    PostSumcheck post{};
    RingSwitch ring{};
};

struct GkrPlan;

// All input and output ranges must be disjoint, except the ignored bits pointer
// when using a prepacked table. Keep buffers alive until their stream work completes.
// With columns enabled, supply original bits and leave packed, row_images, and prefix
// null. Each replay packs that same table for GKR. Valid World parameters bound column sums.
// Replay runs the column fold if present and resets GKR from the resulting prefix.
// Supports World BitZ's shape geometry. Other caller-side parameter checks are separate.
cudaError_t make_plan(GkrPlan**, unsigned row_log, unsigned column_log, Inputs, Outputs,
                      unsigned tail_pairs = 1024);
cudaError_t pack(unsigned row_log, unsigned column_log, const uint32_t* bits,
                 uint32_t* packed, cudaStream_t);
cudaError_t prepare_transcript(ShakeState*, const uint8_t* absorbed_bytes, uint64_t byte_count,
                               cudaStream_t);
cudaError_t prepare_prefix(GkrState*, const uint8_t* absorbed_bytes, uint64_t byte_count,
                           unsigned column_log, cudaStream_t);
// Call after previous launches complete. Keeps the plan's scratch allocations.
cudaError_t rebind(GkrPlan*, Inputs, Outputs);
cudaError_t launch(const GkrPlan*, cudaStream_t);
void destroy(GkrPlan*);
uint64_t message_count(unsigned row_log, unsigned column_log);
// Available after a successful ring switch and until the next replay or destroy.
// Length is 2^(row_log + column_log - 7); the input bits remain the packed witness.
const F128* ring_basis(const GkrPlan*);
RingBasisFactors ring_basis_factors(const GkrPlan*);
// Use on the replay stream for export or a dense consumer.
cudaError_t materialize_ring_basis(const GkrPlan*, const F128** basis, cudaStream_t);
// Enqueue after a ring replay on the same stream, or after waiting for it.
// Uses plan scratch and writes a single result to a separate device buffer.
cudaError_t check_ring_basis(const GkrPlan*, unsigned* valid, cudaStream_t);

} // namespace bitz_cuda
