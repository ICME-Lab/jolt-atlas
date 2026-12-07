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

struct Inputs {
    const uint32_t* bits;  // column-major, bit i % 32 in word i / 32
    const F128* row_images;
    const GkrState* prefix;  // transcript after sampling the column point, low coordinate first
    const uint32_t* packed = nullptr; // optional prepacked table from pack(), count / 32 words
};

struct GkrTiming {
    u64 shake_ns;
    u64 finish_reduce_ns;
    u64 tail_arithmetic_ns;
};

struct Outputs {
    GkrState* state;
    F128* messages;  // two field elements per round and per layer close
    F128* row_weights;
    F128* column_weights;
    F128* target;
    GkrTiming* timing = nullptr; // optional, diagnostic launches only
};

struct GkrPlan;

enum class GkrVariant { baseline, paired_short_columns, delayed_leaf, automatic };

// All input and output ranges must be disjoint, except the ignored bits pointer
// when using a prepacked table. Keep buffers alive until their stream work completes.
// Replay resets the working state from input.prefix, without host readback.
// Supports World BitZ's shape geometry. Other caller-side parameter checks are separate.
cudaError_t make_plan(GkrPlan**, unsigned row_log, unsigned column_log, Inputs, Outputs,
                      unsigned tail_pairs = 1024, unsigned lookahead_pairs = 0,
                      GkrVariant variant = GkrVariant::automatic);
cudaError_t pack(unsigned row_log, unsigned column_log, const uint32_t* bits,
                 uint32_t* packed, cudaStream_t);
cudaError_t prepare_prefix(GkrState*, const uint8_t* absorbed_bytes, uint64_t byte_count,
                           unsigned column_log, cudaStream_t);
// Call after previous launches complete. Keeps the plan's scratch allocations.
cudaError_t rebind(GkrPlan*, Inputs, Outputs);
cudaError_t launch(const GkrPlan*, cudaStream_t);
void destroy(GkrPlan*);
uint64_t message_count(unsigned row_log, unsigned column_log);
unsigned lookahead_steps(const GkrPlan*);

} // namespace bitz_cuda
