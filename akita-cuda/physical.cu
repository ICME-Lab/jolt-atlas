#include "kernel_common.cuh"
#include "physical_math.cuh"
#include "workspace.cuh"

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

extern "C" unsigned akita_cuda_prepare_physical(const uint8_t* digits, size_t live, unsigned digit_bits,
    const PhysicalSegment* segments, size_t segment_count, size_t response_len, unsigned ring,
    unsigned limbs, unsigned basis_bits, Ext** response, uint64_t norm[2]) {
    *response = nullptr;
    if (!digits || !live || !digit_bits || digit_bits > 8 || !segments || !segment_count ||
        !response_len || !ring || !limbs || !basis_bits || basis_bits >= 64 ||
        limbs > 126 / basis_bits || (limbs - 1) * basis_bits + digit_bits > 126 || response_len > live / limbs)
        return cudaErrorInvalidValue;
    size_t cursor = 0, partial_count = 0;
    for (size_t i = 0; i < segment_count; ++i) {
        const auto segment = segments[i];
        if (segment.response_offset != cursor || !segment.length || segment.length % ring ||
            segment.length > response_len - cursor || segment.witness_offset > live ||
            segment.length > (live - segment.witness_offset) / limbs) return cudaErrorInvalidValue;
        cursor += segment.length;
        partial_count += blocks(segment.length);
    }
    if (cursor != response_len) return cudaErrorInvalidValue;

    void *values = nullptr, *partials = nullptr, *temporary = nullptr;
    cudaError_t status = scratch_allocate(&values, response_len * sizeof(Ext));
    if (status == cudaSuccess) status = scratch_allocate(&partials, partial_count * sizeof(ExactNorm));
    if (status == cudaSuccess && partial_count > 1)
        status = scratch_allocate(&temporary, blocks(partial_count) * sizeof(ExactNorm));
    ExactNorm result{};
    if (status == cudaSuccess) {
        auto* output = static_cast<Ext*>(values);
        auto* sums = static_cast<ExactNorm*>(partials);
        size_t offset = 0;
        for (size_t i = 0; i < segment_count; ++i) {
            const auto segment = segments[i];
            const size_t count = blocks(segment.length);
            recompose<<<count, threads>>>(Digits{digits, live, digit_bits}, segment, ring, limbs,
                                         basis_bits, output, sums + offset);
            offset += count;
        }
        auto* work = static_cast<ExactNorm*>(temporary);
        for (size_t count = partial_count; count > 1;) {
            const size_t next = blocks(count);
            reduce_norm<<<next, threads>>>(sums, count, work);
            std::swap(work, sums);
            count = next;
        }
        status = cudaGetLastError();
        if (status == cudaSuccess) status = cudaMemcpy(&result, sums, sizeof(result), cudaMemcpyDeviceToHost);
        else cudaStreamSynchronize(nullptr);
    }
    scratch_release(partials);
    scratch_release(temporary);
    if (status != cudaSuccess || result.overflow) {
        scratch_release(values);
        return status != cudaSuccess ? status : cudaErrorInvalidValue;
    }
    *response = static_cast<Ext*>(values);
    norm[0] = result.sum.lo;
    norm[1] = result.sum.hi;
    return cudaSuccess;
}

extern "C" void akita_cuda_free_physical(Ext* response) { scratch_release(response); }

}  // namespace akita_cuda
