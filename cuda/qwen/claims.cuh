#pragma once

#include "product.cuh"

namespace qwen_cuda {

struct BasisAxis {
    const Ext* point; // binary coordinates, least significant first
    const Ext* weights; // optional precomputed axis table
    unsigned bits;
    size_t divisor, period;
    const uint32_t* indices; // optional per-cell logical axis index
    unsigned triangular{}; // 1 selects the row, 2 the packed key rank, 3 the physical key
    const Ext* cache{};    // canonical equality factors, split for large axes
    AttentionWindow window{};
};

inline constexpr unsigned claim_threads = 128, claim_form_max_blocks = 2048;

struct ClaimBlock {
    unsigned form, part;
};

struct ClaimGrid {
    const ClaimBlock* blocks{};
    unsigned count{};
};

__host__ __device__ constexpr unsigned claim_blocks(size_t count) {
    const size_t blocks = count ? 1 + (count - 1) / claim_threads : 0;
    return blocks < claim_form_max_blocks ? unsigned(blocks) : claim_form_max_blocks;
}

struct ClaimBasis {
    const Ext* point;
    Ext* cache;
    unsigned bits;
};
struct ClaimBases {
    const ClaimBasis* tables;
    ClaimGrid grid;
};

__host__ __device__ constexpr unsigned basis_low_bits(unsigned bits) {
    return bits <= 10 ? bits : (bits + 1) / 2;
}

cudaError_t record_claim_bases(ClaimBases input, cudaStream_t stream);

// One portion of a v16 opening basis. The device descriptor contains only
// public geometry and pointers to device-generated field values.
struct ClaimForm {
    const Ext* mixing;
    Ext constant;
    BasisAxis axis[3];
    unsigned dimensions;
    size_t count, start, stride;
    const uint32_t* cells; // UINT32_MAX denotes a public zero
    const SequenceBlock* sequence{}; // same source-cell map as the arithmetic operand
    size_t basis_offset{}, clip_begin{};
    bool clipped{};
    size_t causal_pitch{}, causal_span{}; // place a clipped causal tensor in a padded square
    size_t causal_pairs{}, source_offset{};
    unsigned head_rows{}, radix_limbs{};
    const DigitPlane* planes{};
    size_t destination_width{}, destination_pitch{}; // optional strided rows, pitch 0 broadcasts
    size_t live_inner{}, padded_inner{}; // equality coordinates in the padded equation domain
    const Ext* source_mixing{}; // coefficient of a form within one authenticated digit claim
    const AttentionWindow* windows{};
    unsigned window_heads{};
};

inline constexpr size_t claim_weight_tile_rows = 2048;

struct ClaimWeights {
    const ClaimForm* forms;
    unsigned count;
    Ext* coefficients;
    size_t extent;
    size_t largest_form; // scheduling geometry, not a cryptographic bound
    unsigned* valid;
    bool overwrite{}; // contiguous, disjoint forms cover the entire destination
    ClaimWeightTiles tiles{};
    size_t score_head_pairs{}, score_head_pitch{}; // convert packed causal indices to head-major squares
    ClaimGrid grid{};
    unsigned projection_width{}, projection_pitch{};
    const AttentionWindow* windows{};
    unsigned window_heads{};
};

cudaError_t prepare_claim_tiles(ClaimWeights input, unsigned* touched, cudaStream_t stream);
cudaError_t record_claim_weights(ClaimWeights input, cudaStream_t stream);

// Batch v16 opening forms using the equality basis at the pooled challenge.
struct ClaimBatch {
    const Ext* const* values;
    Ext* point;
    Ext* mixing;
    Ext* combined;
    unsigned count;
    akita_cuda::Duplex* transcript;
    unsigned* valid;
};

cudaError_t record_claim_batch(ClaimBatch in, cudaStream_t stream);

struct ClaimTotal {
    const Ext* const* values;
    const unsigned* indices; // choose a group from the full opening batch
    const Ext* mixing;
    Ext* value;
    unsigned count;
};

cudaError_t record_claim_total(ClaimTotal input, cudaStream_t stream);

struct CheckClaimTotal {
    const Ext *left, *right, *expected; // compare sum(left - right) with expected
    unsigned count;
    unsigned* valid;
};
cudaError_t record_check_claim_total(CheckClaimTotal input, cudaStream_t stream);

struct MaximumSums {
    const Ext* weights;
    const int64_t* values; // head-major
    unsigned tokens, heads;
    Ext* sums;
};
cudaError_t record_maximum_sums(MaximumSums input, cudaStream_t stream);

// Terminal point and value go directly into an Akita group. If the logical
// tensor is split, publish the per-shard claim before the compressed rounds.
struct DenseOpening {
    ClaimWeights weights;
    ProductColumn source;
    unsigned variables;
    const Ext* claim;
    bool publish_shard;
    akita_cuda::Duplex* transcript;
    bool virtual_source{}; // v16 emits coefficient before source for virtual tensors
    bool weights_ready{};
};

struct DenseOpeningResult {
    uint8_t* proof;
    Ext *point, *terminal;
    Ext* shard_claim{}; // optional public claim for the logical shard total
    Ext* evaluation{}; // optional native opening evaluation
};

size_t dense_opening_workspace_bytes(DenseOpening in);
cudaError_t record_dense_opening(DenseOpening in, DenseOpeningResult out, void* workspace,
                                size_t bytes, cudaStream_t stream);

// Reduces one already batched evaluation of a signed projection output to
// evaluations of its nibble columns under the same basis.
struct ProjectionDigitReduction {
    ClaimWeights weights;
    const ProductDigits* digits;
    unsigned count;
    const Ext* claim;
    akita_cuda::Duplex* transcript;
};

struct ProjectionDigitResult {
    uint8_t* proof;
    Ext* evaluations; // one value per digit, in little-endian digit order
};

size_t projection_digits_workspace_bytes(ProjectionDigitReduction in);
cudaError_t record_projection_digits(ProjectionDigitReduction in, ProjectionDigitResult out,
                                     void* workspace, size_t bytes, cudaStream_t stream);

} // namespace qwen_cuda
