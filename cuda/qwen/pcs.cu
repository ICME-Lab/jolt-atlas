#include "pcs.cuh"
#include "field_digest.cuh"

#include <algorithm>
#include <memory>
#include <new>
#include <vector>

namespace qwen_cuda {
namespace {
using namespace akita_cuda;

using Plan = std::unique_ptr<CommitmentPlan, decltype(&free_commitment)>;

__global__ void write_digests(uint8_t* bytes, const StatementDigest* placements) {
    const auto slot = placements[blockIdx.x];
    const uint64_t word = commitment_digest_lane(slot.prefix, slot.prefix_bytes, slot.fields, slot.field_count);
    const unsigned lane = threadIdx.x;
    if (lane < 4)
        for (unsigned i = 0; i < 8; ++i)
            bytes[slot.byte_offset + 8 * lane + i] = uint8_t(word >> (8 * i));
}

__global__ void absorb_statement(Duplex* transcript, const uint64_t* statement, size_t words) {
    DuplexWarp channel(*transcript);
    const unsigned lane = threadIdx.x;
    for (size_t first = 0; first < words; first += 32) {
        const unsigned count = unsigned(min(size_t{32}, words - first));
        channel.absorb_words(lane < count ? statement[first + lane] : 0, count);
    }
    channel.store(*transcript);
}

} // namespace

struct LayerPcs {
    std::vector<Plan> plans;
    std::vector<OpeningRootGroup> groups;
    CommitmentWorkspace scratch{};
    const uint64_t* matrix{};
    size_t matrix_fields{};
    bool has_carry{};
};

cudaError_t prepare_layer_pcs(LayerPcs** result, const OpeningLayout& layout,
                             const LayerGroup* groups, unsigned count, bool has_carry,
                             const uint64_t* matrix, size_t matrix_fields, cudaStream_t stream) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    if (!count || !groups || !matrix || !matrix_fields || !stream || layout.levels.empty() ||
        layout.levels[0].groups.size() != size_t(count) + has_carry) return cudaErrorInvalidValue;
    try {
        auto plan = std::make_unique<LayerPcs>();
        plan->matrix = matrix;
        plan->matrix_fields = matrix_fields;
        plan->has_carry = has_carry;
        plan->plans.reserve(count);
        plan->groups.reserve(count);
        for (unsigned i = 0; i < count; ++i) {
            const auto& source = groups[i];
            auto opening = source.opening;
            const auto index = i + unsigned(has_carry);
            const auto length = layout.levels[0].groups[index].source_length;
            if (!opening.source || !opening.point || !opening.value || !opening.digest_prefix ||
                !opening.digest_prefix_bytes || opening.live > length ||
                (source.onehot_lanes && (source.onehot_lanes != 16 ||
                    (opening.live ? opening.live : length) % source.onehot_lanes)) ||
                (opening.commitment.public_payload && opening.commitment.onehot_k != source.onehot_lanes))
                return cudaErrorInvalidValue;
            if (!opening.live) opening.live = length;
            CommitmentPlan* child = nullptr;
            if (!opening.commitment.public_payload) {
                const auto status = prepare_group_commitment(&child, layout, index, source.onehot_lanes,
                    matrix, matrix_fields, stream, true);
                if (status != cudaSuccess) return status;
                opening.commitment = commitment_view(child);
                const auto work = commitment_workspace(child);
                plan->scratch.input_words = std::max(plan->scratch.input_words, work.input_words);
                plan->scratch.product_words = std::max(plan->scratch.product_words, work.product_words);
            }
            plan->plans.emplace_back(child, &free_commitment);
            plan->groups.push_back(opening);
        }
        *result = plan.release();
        return cudaSuccess;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

void free_layer_pcs(LayerPcs* plan) { delete plan; }

CommitmentWorkspace layer_commitment_workspace(const LayerPcs* plan) {
    return plan ? plan->scratch : CommitmentWorkspace{};
}

cudaError_t record_layer_commitment(const LayerPcs* plan, unsigned group,
                                   CommitmentWorkspace work, cudaStream_t stream) {
    if (!plan || group >= plan->groups.size()) return cudaErrorInvalidValue;
    auto* child = plan->plans[group].get();
    if (!child) return cudaSuccess;
    const auto& opening = plan->groups[group];
    return record_commitment(child, opening.source, opening.live, stream, nullptr, work);
}

cudaError_t build_layer_opening(OpeningPlan** result, const LayerPcs* plan,
                                const OpeningLayout& layout, OpeningInput input, cudaStream_t stream) {
    if (!plan || input.groups || input.group_count || bool(input.carry) != plan->has_carry ||
        (input.shared_matrix && input.shared_matrix != plan->matrix) ||
        (input.setup_fields && input.setup_fields != plan->matrix_fields)) return cudaErrorInvalidValue;
    input.groups = plan->groups.data();
    input.group_count = unsigned(plan->groups.size());
    input.shared_matrix = plan->matrix;
    input.setup_fields = plan->matrix_fields;
    return build_opening(result, layout, input, stream);
}

cudaError_t layer_statement_digest(const LayerPcs* plan, unsigned group, size_t offset,
                                   StatementDigest* result) {
    if (!plan || group >= plan->groups.size() || !result) return cudaErrorInvalidValue;
    const auto& opening = plan->groups[group];
    const auto& commitment = opening.commitment;
    *result = {opening.digest_prefix, commitment.public_payload, commitment.public_coefficients,
        offset, opening.digest_prefix_bytes};
    return cudaSuccess;
}

cudaError_t record_statement(Duplex* transcript, uint64_t* statement, size_t words,
                            const StatementDigest* placements, unsigned count, cudaStream_t stream) {
    if (!transcript || !statement || !words || (count && !placements)) return cudaErrorInvalidValue;
    if (count) write_digests<<<count, 32, 0, stream>>>(reinterpret_cast<uint8_t*>(statement), placements);
    absorb_statement<<<1, 32, 0, stream>>>(transcript, statement, words);
    return cudaPeekAtLastError();
}

} // namespace qwen_cuda
