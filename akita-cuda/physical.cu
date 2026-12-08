#include "kernel_common.cuh"
#include "opening_kernels.cuh"
#include "workspace.cuh"

#include <new>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 256;

__device__ ExactNorm warp_sum(ExactNorm value) {
    for (unsigned shift = 16; shift; shift >>= 1) {
        value = add_norm(value, {{__shfl_down_sync(0xffffffffu, value.sum.lo, shift),
                                  __shfl_down_sync(0xffffffffu, value.sum.hi, shift)},
                                 __shfl_down_sync(0xffffffffu, value.overflow, shift)});
    }
    return value;
}

__device__ void store_block_norm(ExactNorm value, ExactNorm* output) {
    __shared__ ExactNorm sums[threads / 32];
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    value = warp_sum(value);
    if (lane == 0) sums[warp] = value;
    __syncthreads();
    if (warp == 0) value = warp_sum(lane < threads / 32 ? sums[lane] : ExactNorm{});
    if (threadIdx.x == 0) output[blockIdx.x] = value;
}

struct Digits {
    const uint8_t* digits;
    size_t live_digits;
    unsigned digit_bits;
    bool indirect_digits = false;
};

__global__ void recompose(Digits input, PhysicalSegment segment, unsigned ring, unsigned limbs,
                          unsigned basis_bits, Ext* response, ExactNorm* partials) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    ExactNorm local{};
    if (i < segment.length) {
        const size_t base = segment.witness_offset + (i / ring) * (size_t(ring) * limbs) + i % ring;
        Wide value{};
        for (unsigned j = limbs; j-- > 0;) {
            value = append_digit(value, basis_bits, read_digit(input, base + size_t(j) * ring));
        }
        local = physical_value(value, response[segment.response_offset + i]);
    }
    store_block_norm(local, partials);
}

__global__ void reduce_norm(const ExactNorm* input, size_t count, ExactNorm* output) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    store_block_norm(i < count ? input[i] : ExactNorm{}, output);
}

size_t blocks(size_t entries) { return (entries + threads - 1) / threads; }

}  // namespace

struct PhysicalPlan {
    Stage1Input witness{};
    PhysicalSchedule schedule{};
    std::vector<PhysicalSegment> segments;
    Ext* response{};
    ExactNorm* partials[2]{};
    const ExactNorm* norm{};
    size_t count{};
};

void free_physical(PhysicalPlan* plan) {
    if (!plan) return;
    scratch_release(plan->response);
    for (auto* p : plan->partials) scratch_release(p);
    delete plan;
}

cudaError_t build_physical(PhysicalPlan** result, Stage1Input witness, PhysicalSchedule schedule) {
    *result = nullptr;
    const auto [segments, segment_count, len, ring, limbs, bits, cap] = schedule;
    const auto live = witness.live_digits;
    if (!witness.digits || !live || !witness.digit_bits || witness.digit_bits > 8 ||
        !segments || !segment_count || !len || !ring || !limbs || !bits || bits >= 64 ||
        limbs > 126 / bits || (limbs - 1) * bits + witness.digit_bits > 126 || len > live / limbs)
        return cudaErrorInvalidValue;

    size_t cursor = 0, count = 0;
    for (size_t i = 0; i < segment_count; ++i) {
        const auto segment = segments[i];
        if (segment.response_offset != cursor || !segment.length || segment.length % ring ||
            segment.length > len - cursor || segment.witness_offset > live ||
            segment.length > (live - segment.witness_offset) / limbs) return cudaErrorInvalidValue;
        cursor += segment.length;
        count += blocks(segment.length);
    }
    if (cursor != len) return cudaErrorInvalidValue;

    auto* plan = new (std::nothrow) PhysicalPlan{};
    if (!plan) return cudaErrorMemoryAllocation;
    plan->witness = witness;
    plan->schedule = schedule;
    plan->schedule.segments = nullptr;
    plan->count = count;
    try {
        plan->segments.assign(segments, segments + segment_count);
    } catch (const std::bad_alloc&) {
        free_physical(plan);
        return cudaErrorMemoryAllocation;
    }
    auto status = scratch_allocate(reinterpret_cast<void**>(&plan->response), len * sizeof(Ext));
    if (status == cudaSuccess)
        status = scratch_allocate(reinterpret_cast<void**>(&plan->partials[0]), count * sizeof(ExactNorm));
    if (status == cudaSuccess && count > 1)
        status = scratch_allocate(reinterpret_cast<void**>(&plan->partials[1]), blocks(count) * sizeof(ExactNorm));
    if (status != cudaSuccess) {
        free_physical(plan);
        return status;
    }
    unsigned slot = 0;
    for (size_t n = count; n > 1; n = blocks(n)) slot ^= 1;
    plan->norm = plan->partials[slot];
    *result = plan;
    return cudaSuccess;
}

cudaError_t record_physical(const PhysicalPlan* plan, cudaStream_t stream) {
    const auto& witness = plan->witness;
    const auto& schedule = plan->schedule;
    const Digits digits{witness.digits, witness.live_digits, witness.digit_bits, bool(witness.indirect_digits)};
    size_t offset = 0;
    auto* partials = plan->partials[0];
    for (const auto segment : plan->segments) {
        const size_t count = blocks(segment.length);
        recompose<<<count, threads, 0, stream>>>(digits, segment, schedule.ring, schedule.limbs,
            schedule.basis_bits, plan->response, partials + offset);
        offset += count;
    }
    unsigned slot = 0;
    for (size_t n = plan->count; n > 1;) {
        const size_t next = blocks(n);
        reduce_norm<<<next, threads, 0, stream>>>(plan->partials[slot], n, plan->partials[1 - slot]);
        slot ^= 1;
        n = next;
    }
    return cudaGetLastError();
}

const Ext* physical_response(const PhysicalPlan* plan) { return plan->response; }
const ExactNorm* physical_norm(const PhysicalPlan* plan) { return plan->norm; }

}  // namespace akita_cuda
