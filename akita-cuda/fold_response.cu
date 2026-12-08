#include "fold_response.cuh"
#include "commitment_math.cuh"
#include "kernel_common.cuh"

#include <algorithm>
#include <new>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 128, max_blocks = 1024, blocks_per_part = 8;

struct Digits {
    const uint8_t* digits;
    size_t live_digits;
    unsigned digit_bits;
    unsigned indirect_digits{};
};

template<bool packed>
__global__ void fold_blocks(FoldResponseInput input, CommitDecomposition decomposition,
                            size_t count, int64_t* partials, unsigned* success) {
    const size_t first = size_t(blockIdx.y) * blocks_per_part;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        const unsigned coefficient = i & (input.degree - 1);
        const size_t row = i / input.degree;
        const unsigned plane = row % input.digit_planes;
        const size_t position = row / input.digit_planes;
        int64_t total = 0;
        for (size_t b = first; b < min(size_t(input.blocks), first + blocks_per_part); ++b) {
            const size_t base = (b * input.positions + position) * input.degree;
            if (base >= input.live_coefficients) continue;
            const unsigned start = input.term_offsets[b], end = input.term_offsets[b + 1];
            if (start > end || end > input.term_count || (!b && start) ||
                (b + 1 == input.blocks && end != input.term_count)) {
                atomicExch(success, 0u);
                continue;
            }
            for (unsigned t = start; t < end; ++t) {
                const auto term = input.terms[t];
                if (term.position >= input.degree) {
                    atomicExch(success, 0u);
                    continue;
                }
                const size_t at = base + ((coefficient - term.position) & (input.degree - 1));
                int value;
                if constexpr (packed) {
                    const auto* digits = static_cast<const uint8_t*>(input.source);
                    value = read_digit(Digits{digits, input.live_coefficients, input.digit_bits}, at);
                } else {
                    const auto* fields = static_cast<const uint64_t*>(input.source);
                    value = commit_digit(at < input.live_coefficients ? fields[at] : 0, plane, decomposition);
                }
                const int factor = coefficient < term.position ? -int(term.coefficient) : int(term.coefficient);
                total += int64_t(value) * factor;
            }
        }
        partials[blockIdx.y * count + i] = total;
    }
}

__global__ void merge(const int64_t* partials, size_t count, size_t parts, int64_t* response, unsigned* success) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        int64_t total = 0;
        for (size_t b = 0; b < parts; ++b) total += partials[b * count + i];
        if (total < INT32_MIN || total > INT32_MAX) atomicExch(success, 0u);
        response[i] = total;
    }
}

__global__ void begin(unsigned* success) { *success = 1; }

} // namespace

struct FoldResponsePlan {
    FoldResponseInput input;
    CommitDecomposition decomposition;
    size_t count, parts;
    int64_t* partials{};
};

cudaError_t prepare_fold_response(FoldResponsePlan** result, FoldResponseInput input) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    if (!input.source || !input.term_offsets || (!input.terms && input.term_count) ||
        !input.positions || !input.blocks || !input.live_coefficients ||
        input.degree < 32 || input.degree > 2048 || (input.degree & (input.degree - 1)) ||
        !input.digit_bits || input.digit_bits > (input.packed ? 8u : 16u) ||
        !input.digit_planes || (input.packed && input.digit_planes != 1) ||
        input.digit_planes > (64 + input.digit_bits - 1) / input.digit_bits + 1)
        return cudaErrorInvalidValue;
    const size_t ring_size = size_t(input.positions) * input.degree;
    const size_t count = ring_size * input.digit_planes;
    const size_t parts = (size_t(input.blocks) + blocks_per_part - 1) / blocks_per_part;
    if (parts > 65535 || input.blocks > SIZE_MAX / ring_size || input.live_coefficients > input.blocks * ring_size
        || (input.live_coefficients - 1) / ring_size + 1 != input.blocks
        || (input.packed && input.live_coefficients > SIZE_MAX / input.digit_bits)
        || count > SIZE_MAX / sizeof(int64_t) / parts)
        return cudaErrorInvalidValue;
    const auto decomposition = input.packed ? CommitDecomposition{}
        : commit_decomposition(input.digit_planes, input.digit_bits);
    auto* plan = new (std::nothrow) FoldResponsePlan{input, decomposition, count, parts};
    if (!plan) return cudaErrorMemoryAllocation;
    const auto status = cudaMalloc(&plan->partials, count * parts * sizeof(int64_t));
    if (status == cudaSuccess) *result = plan;
    else free_fold_response(plan);
    return status;
}

size_t fold_response_coefficients(const FoldResponsePlan* plan) { return plan ? plan->count : 0; }

cudaError_t record_fold_response(const FoldResponsePlan* plan, int64_t* response, unsigned* success,
                                 cudaStream_t stream) {
    if (!plan || !response || !success) return cudaErrorInvalidValue;
    const unsigned blocks = unsigned(std::min<size_t>(max_blocks, (plan->count + threads - 1) / threads));
    const dim3 grid(blocks, unsigned(plan->parts));
    begin<<<1, 1, 0, stream>>>(success);
    if (plan->input.packed)
        fold_blocks<true><<<grid, threads, 0, stream>>>(plan->input, plan->decomposition,
            plan->count, plan->partials, success);
    else
        fold_blocks<false><<<grid, threads, 0, stream>>>(plan->input, plan->decomposition,
            plan->count, plan->partials, success);
    merge<<<blocks, threads, 0, stream>>>(plan->partials, plan->count, plan->parts, response, success);
    return cudaGetLastError();
}

void free_fold_response(FoldResponsePlan* plan) {
    if (!plan) return;
    if (plan->partials) cudaFree(plan->partials);
    delete plan;
}

} // namespace akita_cuda
