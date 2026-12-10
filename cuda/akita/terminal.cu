#include "terminal.cuh"
#include "duplex.cuh"
#include "physical_math.cuh"

#include <cub/device/device_scan.cuh>
#include <algorithm>
#include <new>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 256, max_blocks = 1024;

unsigned grid(size_t count) {
    return unsigned(std::min<size_t>(max_blocks, (count + threads - 1) / threads));
}

__device__ uint64_t zigzag(int64_t value) {
    return (uint64_t(value) << 1) ^ (value < 0 ? UINT64_MAX : 0);
}

__global__ void lengths(TerminalInput input, uint64_t* sizes, ExactNorm* norms) {
    __shared__ ExactNorm scratch[threads];
    ExactNorm norm{};
    const auto cap = uint64_t(input.max_payload_bytes) * 8;
    const bool available = !input.response_success || *input.response_success;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < input.count;
         i += gridDim.x * blockDim.x) {
        const int64_t value = available ? input.response[i] : 0;
        const uint64_t magnitude = value < 0 ? uint64_t{0} - uint64_t(value) : uint64_t(value);
        const uint64_t u = zigzag(value);
        const uint64_t length = (u >> input.rice_low_bits) + 1 + input.rice_low_bits;
        const bool valid = available && magnitude <= input.linf_cap && u < (uint64_t{1} << input.zigzag_width)
            && length <= cap;
        norm = add_norm(norm, {wide(magnitude, magnitude), valid ? 0u : 2u});
        sizes[i] = valid ? length : 0;
    }
    scratch[threadIdx.x] = norm;
    for (unsigned stride = threads / 2; stride; stride >>= 1) {
        __syncthreads();
        if (threadIdx.x < stride) scratch[threadIdx.x] = add_norm(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
    }
    if (!threadIdx.x) {
        norms[blockIdx.x] = scratch[0];
        if (!blockIdx.x) sizes[input.count] = 0; // sentinel for the exclusive scan
    }
}

__global__ void validate(TerminalInput input, const uint64_t* offsets, const ExactNorm* norms,
                         unsigned blocks, TerminalRecords* out) {
    __shared__ ExactNorm scratch[threads];
    ExactNorm norm{};
    for (unsigned i = threadIdx.x; i < blocks; i += threads) norm = add_norm(norm, norms[i]);
    scratch[threadIdx.x] = norm;
    for (unsigned stride = threads / 2; stride; stride >>= 1) {
        __syncthreads();
        if (threadIdx.x < stride) scratch[threadIdx.x] = add_norm(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
    }
    if (!threadIdx.x) {
        const uint64_t bits = offsets[input.count];
        const Wide a = scratch[0].sum, b = input.l2_sq_cap;
        const unsigned flags = scratch[0].overflow;
        const bool norm_valid = !input.check_l2 || (!(flags & 1) &&
            (a.hi < b.hi || (a.hi == b.hi && a.lo <= b.lo)));
        out->success = (!input.response_success || *input.response_success) &&
            !(flags & 2) && norm_valid && bits <= uint64_t(input.max_payload_bytes) * 8
            && input.transcript->absorb <= 17 && input.transcript->squeeze <= 17;
        out->l2_sq = a;
        out->proof_size = out->success ? 4 + unsigned((bits + 7) / 8) : 0;
    }
}

__global__ void pack(TerminalInput input, const uint64_t* offsets, const TerminalRecords* out, uint8_t* proof) {
    if (!out->success) return;
    const unsigned bytes = out->proof_size - 4;
    if (blockIdx.x == 0 && threadIdx.x < 4) proof[threadIdx.x] = uint8_t(bytes >> (threadIdx.x * 8));
    for (size_t byte = size_t(blockIdx.x) * blockDim.x + threadIdx.x; byte < bytes;
         byte += gridDim.x * blockDim.x) {
        const uint64_t base = uint64_t(byte) * 8;
        unsigned lo = 0, hi = input.count;
        while (lo + 1 < hi) {
            const unsigned mid = lo + (hi - lo) / 2;
            if (offsets[mid] <= base) lo = mid;
            else hi = mid;
        }
        unsigned word = 0;
        uint64_t u = zigzag(input.response[lo]);
        for (unsigned b = 0; b < 8 && base + b < offsets[input.count]; ++b) {
            if (base + b == offsets[lo + 1]) u = zigzag(input.response[++lo]);
            const uint64_t local = base + b - offsets[lo];
            const uint64_t unary = u >> input.rice_low_bits;
            const bool bit = local < unary || (local > unary && ((u >> (local - unary - 1)) & 1));
            word |= unsigned(bit) << b;
        }
        proof[4 + byte] = uint8_t(word);
    }
}

__global__ void bind(const TerminalInput input, const uint8_t* proof, TerminalRecords* out) {
    if (!out->success) return;
    const size_t bytes = out->proof_size - 4;
    DuplexWarp transcript(*input.transcript);
    transcript.absorb_words(bytes, 1);
    const size_t words = (bytes + 7) / 8;
    for (size_t start = 0; start < words; start += 32) {
        const unsigned take = unsigned(min(size_t{32}, words - start));
        const size_t offset = 8 * (start + threadIdx.x);
        uint64_t word = 0;
        #pragma unroll
        for (unsigned b = 0; b < 8; ++b)
            if (offset + b < bytes) word |= uint64_t(proof[4 + offset + b]) << (8 * b);
        transcript.absorb_words(word, take);
    }
    transcript.store(out->transcript);
}

} // namespace

struct TerminalPlan {
    TerminalInput input;
    TerminalRecords* output;
    uint64_t* sizes{}, *offsets{};
    ExactNorm* norms{};
    void* scan{};
    size_t scan_bytes{};
};

cudaError_t prepare_terminal(TerminalPlan** result, TerminalInput input, TerminalRecords* output) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    if (!output || !input.response || !input.transcript || !input.count || input.count >= INT32_MAX ||
        !input.max_payload_bytes || input.max_payload_bytes > UINT32_MAX - 4 ||
        !input.zigzag_width || input.zigzag_width > 63 || input.rice_low_bits > input.zigzag_width ||
        uint64_t(input.count) > UINT64_MAX / (uint64_t(input.max_payload_bytes) * 8))
        return cudaErrorInvalidValue;
    auto* plan = new (std::nothrow) TerminalPlan{input, output};
    if (!plan) return cudaErrorMemoryAllocation;
    const size_t bytes = size_t(input.count + 1) * sizeof(uint64_t);
    auto status = cudaMalloc(&plan->sizes, bytes);
    if (status == cudaSuccess) status = cudaMalloc(&plan->offsets, bytes);
    if (status == cudaSuccess) status = cudaMalloc(&plan->norms, grid(input.count) * sizeof(ExactNorm));
    if (status == cudaSuccess) status = cub::DeviceScan::ExclusiveSum(
        nullptr, plan->scan_bytes, plan->sizes, plan->offsets, input.count + 1);
    if (status == cudaSuccess) status = cudaMalloc(&plan->scan, plan->scan_bytes);
    if (status == cudaSuccess) *result = plan;
    else free_terminal(plan);
    return status;
}

size_t terminal_proof_capacity(const TerminalPlan* plan) {
    return plan ? 4 + plan->input.max_payload_bytes : 0;
}

cudaError_t record_terminal(const TerminalPlan* plan, uint8_t* proof, size_t capacity, cudaStream_t stream) {
    if (!plan || !proof || capacity < terminal_proof_capacity(plan)) return cudaErrorInvalidValue;
    const auto input = plan->input;
    const unsigned blocks = grid(input.count);
    lengths<<<blocks, threads, 0, stream>>>(input, plan->sizes, plan->norms);
    size_t bytes = plan->scan_bytes;
    const auto status = cub::DeviceScan::ExclusiveSum(
        plan->scan, bytes, plan->sizes, plan->offsets, input.count + 1, stream);
    if (status != cudaSuccess) return status;
    validate<<<1, threads, 0, stream>>>(input, plan->offsets, plan->norms, blocks, plan->output);
    pack<<<grid(input.max_payload_bytes), threads, 0, stream>>>(input, plan->offsets, plan->output, proof);
    bind<<<1, 32, 0, stream>>>(input, proof, plan->output);
    return cudaGetLastError();
}

void free_terminal(TerminalPlan* plan) {
    if (!plan) return;
    if (plan->sizes) cudaFree(plan->sizes);
    if (plan->offsets) cudaFree(plan->offsets);
    if (plan->norms) cudaFree(plan->norms);
    if (plan->scan) cudaFree(plan->scan);
    delete plan;
}

} // namespace akita_cuda
