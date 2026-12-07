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
};

struct Outputs {
    GkrState* state;
    F128* messages;  // two field elements per round and per layer close
    F128* row_weights;
    F128* column_weights;
    F128* target;
};

struct GkrPlan;

// Buffers supplied by the caller must remain valid until all launches complete.
// Replay resets the working state from input.prefix, without host readback.
// Supports World BitZ's shape geometry. Other caller-side parameter checks are separate.
cudaError_t make_plan(GkrPlan**, unsigned row_log, unsigned column_log, Inputs, Outputs,
                      unsigned tail_pairs = 1024, unsigned lookahead_pairs = 8192);
cudaError_t launch(const GkrPlan*, cudaStream_t);
void destroy(GkrPlan*);
uint64_t message_count(unsigned row_log, unsigned column_log);

} // namespace bitz_cuda
