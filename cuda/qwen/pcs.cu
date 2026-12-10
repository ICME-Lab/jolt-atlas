#include "pcs.cuh"
#include "shout.cuh"
#include "field_digest.cuh"

#include <algorithm>
#include <new>
#include <vector>

namespace qwen_cuda {
namespace {

__global__ void encode(const int32_t* src, uint64_t* dst, size_t count) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const int64_t value = src[i];
        dst[i] = value < 0 ? akita_cuda::modulus - uint64_t(-value) : uint64_t(value);
    }
}

struct Source {
    LayerPcsSource input;
    akita_cuda::CommitmentPlan* owned{};
};

} // namespace

struct LayerPcsPlan {
    std::vector<Source> sources;
    std::vector<akita_cuda::OpeningRootGroup> groups;
    const uint64_t* setup;
    size_t fields;
    bool has_carry;

    ~LayerPcsPlan() {
        for (const auto& source : sources)
            if (source.owned) akita_cuda::free_commitment(source.owned);
    }
};

cudaError_t prepare_layer_commitments(LayerPcsPlan** out, const akita_cuda::OpeningLayout& layout,
    const LayerPcsSource* sources, size_t count, bool has_carry, const uint64_t* setup,
    size_t setup_fields, cudaStream_t stream) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (layout.levels.empty() || !sources || !count || !setup || !setup_fields || !stream ||
        count + unsigned(has_carry) != layout.levels.front().groups.size()) return cudaErrorInvalidValue;

    auto* plan = new (std::nothrow) LayerPcsPlan{{}, {}, setup, setup_fields, has_carry};
    if (!plan) return cudaErrorMemoryAllocation;
    cudaError_t status = cudaSuccess;
    try {
        plan->sources.reserve(count);
        plan->groups.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const auto& source = sources[i];
            const auto index = unsigned(i) + unsigned(has_carry);
            const auto& group = layout.levels.front().groups[index];
            const bool selector = source.selectors;
            const bool reuse = source.reused.public_payload;
            if (!source.live || source.live > group.source_length || !source.prefix ||
                !source.prefix_bytes || !source.point || !source.evaluation ||
                (selector && (source.coefficients || source.fields || source.live % shout_lanes)) ||
                (!selector && (!source.fields || (!reuse && !source.coefficients))) ||
                (reuse && (source.reused.input_digit_bits ||
                    source.reused.onehot_k != (selector ? shout_lanes : 0)))) {
                status = cudaErrorInvalidValue;
                break;
            }
            auto& item = plan->sources.emplace_back(Source{source});
            if (!reuse)
                status = akita_cuda::prepare_group_commitment(&item.owned, layout, index,
                    selector ? shout_lanes : 0, setup, setup_fields, stream);
            if (status != cudaSuccess) break;
            const void* values = selector ? static_cast<const void*>(source.selectors) : source.fields;
            plan->groups.push_back({values,
                reuse ? source.reused : akita_cuda::commitment_view(item.owned), source.point,
                source.evaluation, source.prefix, source.prefix_bytes, false, source.live});
        }
    } catch (const std::bad_alloc&) {
        status = cudaErrorMemoryAllocation;
    }
    if (status == cudaSuccess) *out = plan;
    else delete plan;
    return status;
}

cudaError_t record_layer_commitments(const LayerPcsPlan* plan, cudaStream_t stream) {
    if (!plan) return cudaErrorInvalidValue;
    for (size_t i = 0; i < plan->sources.size(); ++i) {
        const auto& item = plan->sources[i];
        if (!item.owned) continue;
        const auto& input = item.input;
        if (input.coefficients) {
            const unsigned blocks = unsigned(std::min<size_t>((input.live + 255) / 256, 65535));
            encode<<<blocks, 256, 0, stream>>>(input.coefficients, input.fields, input.live);
            const auto status = cudaPeekAtLastError();
            if (status != cudaSuccess) return status;
        }
        const auto status = akita_cuda::record_commitment(item.owned, plan->groups[i].source, input.live, stream);
        if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
}

cudaError_t build_layer_opening(akita_cuda::OpeningPlan** out, const LayerPcsPlan* commitments,
    const akita_cuda::OpeningLayout& layout, akita_cuda::OpeningInput request, cudaStream_t stream) {
    if (!commitments || bool(request.carry) != commitments->has_carry || request.groups ||
        request.group_count || (request.shared_matrix && request.shared_matrix != commitments->setup) ||
        (request.setup_fields && request.setup_fields != commitments->fields))
        return cudaErrorInvalidValue;
    request.groups = commitments->groups.data();
    request.group_count = unsigned(commitments->groups.size());
    request.shared_matrix = commitments->setup;
    request.setup_fields = commitments->fields;
    return akita_cuda::build_opening(out, layout, request, stream);
}

void free_layer_commitments(LayerPcsPlan* plan) { delete plan; }

namespace {

struct DigestSlot {
    const uint8_t* prefix;
    const uint64_t* fields;
    size_t offset;
    size_t field_count;
    unsigned prefix_bytes;
};

__global__ void bind_commitments(const DigestSlot* slots, uint8_t* statement) {
    const auto entry = slots[blockIdx.x];
    const uint64_t digest = akita_cuda::commitment_digest_lane(entry.prefix, entry.prefix_bytes,
        entry.fields, entry.field_count);
    const unsigned lane = threadIdx.x;
    if (lane < 4)
        for (unsigned i = 0; i < 8; ++i)
            statement[entry.offset + lane * 8 + i] = uint8_t(digest >> (8 * i));
}

__device__ void absorb_span(akita_cuda::DuplexWarp& channel, const uint64_t* words, size_t count) {
    const unsigned lane = threadIdx.x;
    for (size_t i = 0; i < count; i += 17) {
        const unsigned chunk = unsigned(min(size_t{17}, count - i));
        channel.absorb_words(lane < chunk ? words[i + lane] : 0, chunk);
    }
}

__global__ void bind_statement(const uint64_t* preamble, size_t preamble_words,
                               const uint64_t* words, size_t count, akita_cuda::Duplex* transcript) {
    akita_cuda::DuplexWarp channel;
    absorb_span(channel, preamble, preamble_words);
    absorb_span(channel, words, count);
    channel.store(*transcript);
}

} // namespace

struct LayerBindingPlan {
    DigestSlot* slots{};
    uint64_t* statement;
    size_t count, words;

    ~LayerBindingPlan() { if (slots) cudaFree(slots); }
};

cudaError_t prepare_layer_binding(LayerBindingPlan** out, const LayerPcsPlan* commitments,
    const StatementSlot* slots, size_t count, uint64_t* statement, size_t words) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (!commitments || !slots || !statement || !count || !words || words > SIZE_MAX / 8 ||
        count != commitments->groups.size()) return cudaErrorInvalidValue;
    auto* plan = new (std::nothrow) LayerBindingPlan{nullptr, statement, count, words};
    if (!plan) return cudaErrorMemoryAllocation;
    auto status = cudaSuccess;
    try {
        std::vector<DigestSlot> device;
        device.reserve(count);
        std::vector<bool> seen(count);
        size_t end = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto [offset, source] = slots[i];
            if (offset < end || offset > 8 * words || 8 * words - offset < 32 || source >= count || seen[source]) {
                status = cudaErrorInvalidValue;
                break;
            }
            seen[source] = true;
            end = offset + 32;
            const auto& a = commitments->groups[source];
            device.push_back({a.digest_prefix, a.commitment.public_payload, offset,
                a.commitment.public_coefficients, a.digest_prefix_bytes});
        }
        if (status == cudaSuccess) status = cudaMalloc(&plan->slots, count * sizeof(DigestSlot));
        if (status == cudaSuccess) status = cudaMemcpy(plan->slots, device.data(), count * sizeof(DigestSlot),
                                                      cudaMemcpyHostToDevice);
    } catch (const std::bad_alloc&) {
        status = cudaErrorMemoryAllocation;
    }
    if (status == cudaSuccess) *out = plan;
    else delete plan;
    return status;
}

cudaError_t record_layer_binding(const LayerBindingPlan* plan, const uint64_t* preamble,
    size_t preamble_words, akita_cuda::Duplex* transcript, cudaStream_t stream) {
    if (!plan || !preamble || !preamble_words || !transcript) return cudaErrorInvalidValue;
    bind_commitments<<<unsigned(plan->count), 32, 0, stream>>>(plan->slots,
        reinterpret_cast<uint8_t*>(plan->statement));
    bind_statement<<<1, 32, 0, stream>>>(preamble, preamble_words, plan->statement, plan->words, transcript);
    return cudaPeekAtLastError();
}

void free_layer_binding(LayerBindingPlan* plan) { delete plan; }

} // namespace qwen_cuda
