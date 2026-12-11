#pragma once

#include <cuda_runtime.h>
#include "duplex.cuh"

namespace qwen_cuda {

using akita_cuda::Ext;

struct ClaimForm;
struct ClaimWeightTiles {
    const ClaimForm* forms{};
    const unsigned* offsets{};
    const unsigned* form_ids{};
    const unsigned* touched{}; // tiles initialized before the histogram
};

// A partition of the live rows. All weights are device views. The two
// optional numeric weights correspond to digit and address claims.
struct SelectorInterval {
    size_t begin, end;
    const Ext *digit, *address, *form_weight;
    const Ext* form_lanes; // 16 values when form_weight is present
    unsigned width;       // 1..3 checks digit range; 4 means full lane
};

struct SelectorInput {
    const uint8_t* keys;
    const SelectorInterval* intervals; // ordered, device
    unsigned interval_count;
    size_t live;
    unsigned row_variables;
    const Ext* anchor; // first four coordinates belong to the lane
    const Ext *gamma, *beta, *range_tag;
    akita_cuda::Duplex* transcript;
    uint64_t* timing{}; // optional counters before the histogram, row rounds, and completion
    ClaimWeightTiles numeric_tiles{};
    Ext* numeric{};
    size_t numeric_start{};
};

struct SelectorOutput {
    uint8_t* proof; // 48 * (row_variables + 4) + 32 bytes
    Ext *point, *value, *root, *hamming;
    unsigned* valid;
};

size_t selector_workspace_bytes(SelectorInput input);
cudaError_t record_selector(SelectorInput input, SelectorOutput output, void* workspace,
                            size_t bytes, cudaStream_t stream);

} // namespace qwen_cuda
