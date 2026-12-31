#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace akita_cuda {

struct CommitmentMatrix {
    unsigned degree;
    unsigned rows;
    unsigned columns;
    // Device-resident canonical fp64 coefficients, [row][column][coefficient].
    const uint64_t* coefficients;
};

struct CommitmentDigits {
    unsigned count;
    unsigned log_basis;
};

struct CommitmentSlice {
    unsigned begin_block;
    unsigned end_block;
};

struct CommitmentCompression {
    CommitmentMatrix matrix;
    bool quotient_lift;
};

// Host description of one checked Akita singleton commitment. Slices and
// compression maps come from the existing schedule, in its canonical order.
struct CommitmentSchedule {
    CommitmentMatrix inner;
    unsigned blocks;
    unsigned positions_per_block;
    CommitmentDigits inner_digits;
    unsigned recursive_digit_bits; // zero selects canonical fp64 input
    bool tensor_pack_ext2;
    CommitmentMatrix outer{};     // absent for the terminal A-only route
    CommitmentDigits outer_digits{};
    const CommitmentSlice* slices{};
    unsigned slice_count{};
    const CommitmentCompression* maps{};
    unsigned map_count{};
    bool split_inner_matrix{};
    size_t inner_scratch_bytes{}; // zero selects the default budget
    bool retain_outer_quotients{}; // quotient-lift relation material
    unsigned onehot_k{}; // one byte index per block; 0xff is empty
};

struct CommitmentStageView {
    const uint8_t* packed_negative_binary;
    size_t packed_bytes;
    const uint64_t* image;
    const uint64_t* quotient;
    size_t coefficients;
};

struct CommitmentView {
    const uint64_t* inner;
    size_t inner_coefficients;
    const uint64_t* outer;
    size_t outer_coefficients;
    const uint64_t* public_payload; // terminal: same storage as inner
    size_t public_coefficients;
    const CommitmentStageView* stages; // host descriptors, device data
    unsigned stage_count;
    unsigned input_digit_bits; // zero for a canonical fp64 source
    const uint64_t* outer_quotients{};
    unsigned onehot_k{};
};

struct CommitmentTileEvents {
    cudaEvent_t begin, after_forward, after_products, after_reconstruct;
};

struct CommitmentEvents {
    cudaEvent_t after_inner;
    cudaEvent_t after_outer;
    cudaEvent_t after_compression;
    const CommitmentTileEvents* inner_tile{}; // one tile around the middle of A
};

struct CommitmentPlan;
// Prepare fixed matrix transforms on stream outside graph capture. Matrix
// buffers must remain valid until that stream completes preparation. Record
// on the same stream or after a dependency on preparation. Keep each plan
// alive through its last GPU use; its views are replaced by the next record.
cudaError_t prepare_commitment(CommitmentPlan** plan, const CommitmentSchedule& schedule,
                               cudaStream_t stream);
// Events are optional. Supply them while recording a CUDA Graph to record
// device timestamps at the stage boundaries on every replay.
// coefficients is the logical polynomial length, including one-hot zeros.
cudaError_t record_commitment(CommitmentPlan* plan, const void* device_source, size_t coefficients,
                              cudaStream_t stream, const CommitmentEvents* events = nullptr);
CommitmentView commitment_view(const CommitmentPlan* plan);
void free_commitment(CommitmentPlan* plan);

// Fixed ring-switch matrix times a bounded signed coefficient vector.
// All signed source coefficients must satisfy coefficient_bound. Each
// result contains rows * degree canonical coefficients.
enum class RingProduct { Cyclic, Negacyclic, Quotient };
struct RingProductPlan;
cudaError_t prepare_ring_product(RingProductPlan** plan, CommitmentMatrix matrix, unsigned coefficient_bound,
                                 RingProduct operation, cudaStream_t stream);
cudaError_t record_ring_product(const RingProductPlan* plan, const int64_t* centered, uint64_t* result,
                                cudaStream_t stream, uint64_t* negacyclic = nullptr);
void free_ring_product(RingProductPlan* plan);

// D image, its optional ordinary-product quotient and the scheduled H chain.
// E digits are concatenated in relation-group order, then block, D-ring
// subcolumn, digit plane, coefficient order.
struct OpeningMaterialView {
    const uint64_t* image;
    const uint64_t* quotient;
    size_t coefficients;
    const uint64_t* public_payload;
    size_t public_coefficients;
    const CommitmentStageView* stages;
    unsigned stage_count;
};

struct OpeningMaterialPlan;
cudaError_t prepare_opening_material(OpeningMaterialPlan** plan, CommitmentMatrix matrix,
                                     unsigned digit_bits, bool quotient, const CommitmentCompression* maps,
                                     unsigned map_count, cudaStream_t stream);
cudaError_t record_opening_material(const OpeningMaterialPlan* plan, const int8_t* digits, cudaStream_t stream);
OpeningMaterialView opening_material(const OpeningMaterialPlan* plan);
size_t opening_material_digit_count(const OpeningMaterialPlan* plan);
void free_opening_material(OpeningMaterialPlan* plan);

} // namespace akita_cuda
