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

__global__ void encode_signed(const int32_t* source, uint64_t* fields, size_t count) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += size_t(gridDim.x) * blockDim.x)
        fields[i] = signed_digit(source[i]).c0;
}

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
    std::vector<const int32_t*> signed_sources;
    CommitmentWorkspace scratch{};
    const uint64_t* matrix{};
    size_t matrix_fields{};
    bool has_carry{};
};

cudaError_t bind_native_sources(std::vector<LayerGroup>& groups, const OpeningLayout& layout,
                                NativeSources source, const OpeningRootGroup* claims,
                                unsigned count, bool has_carry) {
    if (!claims || count < 4 || layout.levels.empty() ||
        layout.levels[0].groups.size() != size_t(count) + has_carry ||
        !source.input || !source.weights || !source.output || !source.input_fields ||
        !source.weight_fields || !source.output_fields || !source.keys ||
        !source.state_count || !source.weight_count || !source.key_count)
        return cudaErrorInvalidValue;
    const auto& scheduled = layout.levels[0].groups;
    try {
        std::vector<LayerGroup> ordered;
        ordered.reserve(count);
        const auto dense = [&](unsigned i, uint64_t* fields, const int32_t* native, size_t live) {
            auto group = claims[i];
            group.source = fields;
            group.live = live;
            ordered.push_back({group, 0, native});
            return live <= scheduled[i + unsigned(has_carry)].source_length;
        };
        if (!dense(0, source.input_fields, source.input, source.state_count) ||
            !dense(1, source.weight_fields, source.weights, source.weight_count)) return cudaErrorInvalidValue;
        size_t consumed = 0;
        for (unsigned i = 2; i + 1 < count; ++i) {
            const size_t length = scheduled[i + unsigned(has_carry)].source_length;
            if (!length || length % 16 || consumed == source.key_count) return cudaErrorInvalidValue;
            const size_t live = std::min(length / 16, source.key_count - consumed);
            auto group = claims[i];
            group.source = source.keys + consumed;
            group.live = live * 16;
            ordered.push_back({group, 16});
            consumed += live;
        }
        if (consumed != source.key_count ||
            !dense(count - 1, source.output_fields, source.output, source.state_count))
            return cudaErrorInvalidValue;
        groups = std::move(ordered);
        return cudaSuccess;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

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
        plan->signed_sources.reserve(count);
        for (unsigned i = 0; i < count; ++i) {
            const auto& source = groups[i];
            auto opening = source.opening;
            const auto index = i + unsigned(has_carry);
            const auto length = layout.levels[0].groups[index].source_length;
            if (!opening.source || !opening.point || !opening.value || !opening.digest_prefix ||
                !opening.digest_prefix_bytes || opening.live > length ||
                (source.onehot_lanes && ((source.onehot_lanes != 16 && source.onehot_lanes != 256) ||
                    (opening.live ? opening.live : length) % source.onehot_lanes)) ||
                (opening.commitment.public_payload && opening.commitment.onehot_k != source.onehot_lanes) ||
                (source.signed_source && (source.onehot_lanes || opening.monomial)))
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
            plan->signed_sources.push_back(source.signed_source);
        }
        *result = plan.release();
        return cudaSuccess;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

void free_layer_pcs(LayerPcs* plan) { delete plan; }

CommitmentPlan* take_layer_commitment(LayerPcs* plan, unsigned group) {
    return plan && group < plan->plans.size() ? plan->plans[group].release() : nullptr;
}

CommitmentWorkspace layer_commitment_workspace(const LayerPcs* plan) {
    return plan ? plan->scratch : CommitmentWorkspace{};
}

CommitmentWorkspace layer_commitment_workspace(const LayerPcs* plan, unsigned group) {
    if (!plan || group >= plan->plans.size() || !plan->plans[group]) return {};
    return commitment_workspace(plan->plans[group].get());
}

cudaError_t record_layer_commitment(const LayerPcs* plan, unsigned group,
                                   CommitmentWorkspace work, cudaStream_t stream) {
    if (!plan || group >= plan->groups.size()) return cudaErrorInvalidValue;
    auto* child = plan->plans[group].get();
    const auto& opening = plan->groups[group];
    if (const auto* source = plan->signed_sources[group]) {
        constexpr unsigned threads = 256;
        const auto blocks = unsigned(std::min<size_t>((opening.live - 1) / threads + 1, 65535));
        encode_signed<<<blocks, threads, 0, stream>>>(source,
            const_cast<uint64_t*>(static_cast<const uint64_t*>(opening.source)), opening.live);
        const auto status = cudaPeekAtLastError();
        if (status != cudaSuccess) return status;
    }
    if (!child) return cudaSuccess;
    return record_commitment(child, opening.source, opening.live, stream, nullptr, work);
}

SelectorCommitment layer_selector_commitment(const LayerPcs* plan, unsigned group) {
    if (!plan || group >= plan->groups.size()) return {};
    const auto& opening = plan->groups[group];
    const size_t span = commitment_onehot_rows_per_block(plan->plans[group].get());
    const auto k = opening.commitment.onehot_k;
    if (!span || !k || opening.live % k) return {};
    return {static_cast<const uint8_t*>(opening.source), opening.live / k, span,
            commitment_inner_batch_blocks(plan->plans[group].get())};
}

cudaError_t record_selector_inner(const LayerPcs* plan, unsigned group, unsigned first, unsigned count,
                                  CommitmentWorkspace work, cudaStream_t stream) {
    if (!plan || group >= plan->groups.size()) return cudaErrorInvalidValue;
    const auto& opening = plan->groups[group];
    return record_commitment_inner(plan->plans[group].get(), opening.source, opening.live, first, count, stream, work);
}

cudaError_t finish_selector_commitment(const LayerPcs* plan, unsigned group,
                                        CommitmentWorkspace work, cudaStream_t stream) {
    if (!plan || group >= plan->groups.size()) return cudaErrorInvalidValue;
    return finish_commitment(plan->plans[group].get(), plan->groups[group].live, stream, work);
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
