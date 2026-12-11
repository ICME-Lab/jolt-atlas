#pragma once

#include "product.cuh"

namespace qwen_cuda {

struct BasisAxis {
    const Ext* point; // binary coordinates, least significant first
    const Ext* weights; // optional precomputed axis table
    unsigned bits;
    size_t divisor, period;
    const uint32_t* indices; // optional per-cell logical axis index
};

// One portion of a v16 opening basis. The device descriptor contains only
// public geometry and pointers to device-generated field values.
struct ClaimForm {
    const Ext* mixing;
    Ext constant;
    BasisAxis axis[3];
    unsigned dimensions;
    size_t count, start, stride;
    const uint32_t* cells; // UINT32_MAX denotes a public zero
};

struct ClaimWeights {
    const ClaimForm* forms;
    unsigned count;
    Ext* coefficients;
    size_t extent;
    size_t largest_form; // scheduling geometry, not a cryptographic bound
    unsigned* valid;
};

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
};

struct DenseOpeningResult {
    uint8_t* proof;
    Ext *point, *terminal;
    Ext* shard_claim{}; // optional public claim for the logical shard total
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
