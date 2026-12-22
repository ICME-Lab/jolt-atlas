#include "fold_response.cuh"
#include "commitment_math.cuh"
#include "kernel_common.cuh"

#include <algorithm>
#include <new>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 128, max_blocks = 1024, minimum_blocks_per_part = 8;
constexpr size_t partial_budget = 128u << 20;
constexpr unsigned onehot_ring_tile = 8;

struct Digits {
    const uint8_t* digits;
    size_t live_digits;
    unsigned digit_bits;
    unsigned indirect_digits{};
};

// Validate the shared challenge stream once, rather than at each coefficient.
__global__ void validate_challenges(FoldResponseInput input, unsigned* success, const unsigned* challenge_success) {
    if (challenge_success && !*challenge_success) return;
    bool valid = true;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i <= input.blocks || i < input.term_count; i += gridDim.x * blockDim.x) {
        if (i <= input.blocks) {
            const unsigned offset = input.term_offsets[i];
            valid &= offset <= input.term_count;
            if (i == 0) valid &= offset == 0;
            if (i == input.blocks) valid &= offset == input.term_count;
            else {
                const unsigned next = input.term_offsets[i + 1];
                valid &= offset <= next;
                if (input.onehot_shift) valid &= next - offset < 32768 / (2 * onehot_ring_tile);
            }
        }
        if (i < input.term_count) {
            const auto term = input.terms[i];
            valid &= term.position < input.degree;
            if (input.onehot_k) valid &= term.coefficient >= -2 && term.coefficient <= 2;
            if (input.onehot_shift) valid &= term.position % input.onehot_shift == 0;
        }
    }
    if (__syncthreads_or(!valid) && !threadIdx.x) atomicExch(success, 0u);
}

template<bool packed, unsigned Coefficients>
__global__ void fold_blocks(FoldResponseInput input, CommitDecomposition decomposition,
                            size_t count, unsigned blocks_per_part, int64_t* partials, unsigned* success, const unsigned* challenge_success) {
    extern __shared__ int16_t digits[];
    const size_t first = size_t(blockIdx.y) * blocks_per_part;
    const size_t last = min(size_t(input.blocks), first + blocks_per_part);
    const size_t rows = count / input.degree;
    if (challenge_success && !*challenge_success) return;
    // A centered-value overflow in another block must not make the
    // digit-loading barriers divergent in this block.
    __shared__ unsigned valid;
    if (!threadIdx.x) valid = atomicAdd(success, 0u);
    __syncthreads();
    for (size_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const unsigned plane = row % input.digit_planes;
        const size_t position = row / input.digit_planes;
        int64_t total[Coefficients]{};
        if (valid) for (size_t b = first; b < last; ++b) {
            const size_t base = (b * input.positions + position) * input.degree;
            if (base >= input.live_coefficients) continue;
            const unsigned start = input.term_offsets[b], end = input.term_offsets[b + 1];
            if (start == end) continue;
            // All warps in the block reuse this digit plane for every term.
            #pragma unroll
            for (unsigned k = 0; k < Coefficients; ++k) {
                const unsigned i = threadIdx.x + k * blockDim.x;
                const size_t at = base + i;
                int value;
                if constexpr (packed) {
                    value = read_digit(Digits{static_cast<const uint8_t*>(input.source),
                                              input.live_coefficients, input.packed_bits}, at);
                    if (input.digit_planes > 1) {
                        const uint64_t x = value < 0 ? modulus - uint64_t(-value) : uint64_t(value);
                        value = commit_digit(x, plane, decomposition);
                    }
                } else {
                    const auto* fields = static_cast<const uint64_t*>(input.source);
                    const uint64_t x = at < input.live_coefficients ? fields[at] : 0;
                    if (input.centered_single) {
                        const int64_t centered = x > modulus / 2 ? -int64_t(modulus - x) : int64_t(x);
                        const bool outside = centered < INT16_MIN || centered > INT16_MAX;
                        if (outside) atomicExch(success, 0u);
                        value = outside ? 0 : int(centered);
                    } else {
                        value = commit_digit(x, plane, decomposition);
                    }
                }
                digits[i] = int16_t(value);
            }
            __syncthreads();
            for (unsigned t = start; t < end; ++t) {
                const auto term = input.terms[t];
                #pragma unroll
                for (unsigned k = 0; k < Coefficients; ++k) {
                    const unsigned i = threadIdx.x + k * blockDim.x;
                    const int factor = i < term.position ? -int(term.coefficient) : int(term.coefficient);
                    total[k] += int64_t(digits[(i - term.position) & (input.degree - 1)]) * factor;
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (unsigned k = 0; k < Coefficients; ++k)
            partials[blockIdx.y * count + row * input.degree + threadIdx.x + k * blockDim.x] = total[k];
    }
}

__global__ void fold_onehot(FoldResponseInput input, size_t count, unsigned blocks_per_part,
                            int64_t* partials, const unsigned* success, const unsigned* challenge_success) {
    if (challenge_success && !*challenge_success) return;
    extern __shared__ unsigned sums[];
    const auto* indices = static_cast<const uint8_t*>(input.source);
    const size_t first = size_t(blockIdx.y) * blocks_per_part;
    const size_t last = min(size_t(input.blocks), first + blocks_per_part);
    const unsigned rows = input.degree / 16;
    const unsigned row = threadIdx.x % rows;
    const unsigned block_stride = blockDim.x / rows;
    for (size_t position = blockIdx.x; position < input.positions; position += gridDim.x) {
        for (unsigned i = threadIdx.x; i < input.degree; i += blockDim.x) sums[i] = 0;
        __syncthreads();
        if (*success) for (size_t block = first + threadIdx.x / rows; block < last; block += block_stride) {
            const size_t base = (block * input.positions + position) * input.degree + row * 16;
            if (base >= input.live_coefficients) continue;
            const unsigned choice = indices[base / 16];
            if (choice >= 16) continue;
            const unsigned selected = row * 16 + choice;
            for (unsigned t = input.term_offsets[block]; t < input.term_offsets[block + 1]; ++t) {
                const auto term = input.terms[t];
                const unsigned shifted = selected + term.position;
                const int coefficient = shifted < input.degree ? term.coefficient : -int(term.coefficient);
                atomicAdd(sums + (shifted & (input.degree - 1)), static_cast<unsigned>(coefficient));
            }
        }
        __syncthreads();
        for (unsigned i = threadIdx.x; i < input.degree; i += blockDim.x)
            partials[blockIdx.y * count + position * input.degree + i] = static_cast<int32_t>(sums[i]);
        __syncthreads();
    }
}

// Challenges in the shipped one-hot schedules shift by multiples of eight.
// Each thread owns one aligned group of adjacent outputs. Signed additions to the packed
// counters cannot borrow or carry into neighboring slots: an eight-ring tile
// contributes at most 8 * degree * 2 to any slot and the offsets are centered.
template<unsigned Group>
__global__ void fold_onehot_aligned(FoldResponseInput input, size_t count, unsigned blocks_per_part,
                                    int64_t* partials, const unsigned* success, const unsigned* challenge_success) {
    if (challenge_success && !*challenge_success) return;
    extern __shared__ uint8_t choices[];
    const auto* indices = static_cast<const uint8_t*>(input.source);
    const unsigned choices_per_ring = input.degree / 16;
    const size_t first = size_t(blockIdx.y) * blocks_per_part;
    const size_t last = min(size_t(input.blocks), first + blocks_per_part);
    const unsigned output_group = blockIdx.z * blockDim.x + threadIdx.x;
    const unsigned output = output_group * Group;
    const unsigned mask = input.degree - 1;
    const bool active = output < input.degree;
    constexpr uint64_t midpoint = 0x8000800080008000ull;
    for (size_t position = blockIdx.x; position < input.positions; position += gridDim.x) {
        int32_t sums[Group]{};
        if (*success) for (size_t start = first; start < last; start += onehot_ring_tile) {
            const unsigned rings = unsigned(min(size_t{onehot_ring_tile}, last - start));
            for (unsigned i = threadIdx.x; i < rings * choices_per_ring; i += blockDim.x) {
                const size_t ring = start + i / choices_per_ring;
                const size_t index = (ring * input.positions + position) * choices_per_ring + i % choices_per_ring;
                choices[i] = index < input.live_coefficients / 16 ? indices[index] : UINT8_MAX;
            }
            __syncthreads();
            uint64_t a = midpoint, b = midpoint, c = midpoint, d = midpoint;
            if (active) for (unsigned ring = 0; ring < rings; ++ring) {
                const size_t block = start + ring;
                for (unsigned t = input.term_offsets[block]; t < input.term_offsets[block + 1]; ++t) {
                    const auto term = input.terms[t];
                    const unsigned src = (output - term.position) & mask;
                    const unsigned choice = choices[ring * choices_per_ring + src / 16];
                    const unsigned local = choice - (src & (16 - Group));
                    if (local >= Group) continue;
                    const int value = output < term.position ? -int(term.coefficient) : term.coefficient;
                    const uint64_t digit = uint64_t(value) << ((local & 3) * 16);
                    if (local < 4) a += digit;
                    else if (local < 8) b += digit;
                    else if constexpr (Group == 16) {
                        if (local < 12) c += digit;
                        else d += digit;
                    }
                }
            }
            __syncthreads();
            #pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                sums[i] += int((a >> (16 * i)) & 65535) - 32768;
                sums[4 + i] += int((b >> (16 * i)) & 65535) - 32768;
                if constexpr (Group == 16) {
                    sums[8 + i] += int((c >> (16 * i)) & 65535) - 32768;
                    sums[12 + i] += int((d >> (16 * i)) & 65535) - 32768;
                }
            }
        }
        if (active) {
            auto* dst = partials + blockIdx.y * count + position * input.degree + output;
            #pragma unroll
            for (unsigned i = 0; i < Group; ++i) dst[i] = sums[i];
        }
    }
}

template<bool packed>
void launch_fold_blocks(FoldResponseInput input, CommitDecomposition decomposition, size_t count,
                        unsigned parts, unsigned blocks_per_part, int64_t* partials, unsigned* success,
                        cudaStream_t stream, const unsigned* challenge_success) {
    const unsigned lanes = std::min(256u, input.degree);
    const dim3 grid(unsigned(std::min<size_t>(max_blocks, count / input.degree)), parts);
    const size_t shared = input.degree * sizeof(int16_t);
    switch (input.degree / lanes) {
        case 1: fold_blocks<packed, 1><<<grid, lanes, shared, stream>>>(input, decomposition, count, blocks_per_part, partials, success, challenge_success); break;
        case 2: fold_blocks<packed, 2><<<grid, lanes, shared, stream>>>(input, decomposition, count, blocks_per_part, partials, success, challenge_success); break;
        case 4: fold_blocks<packed, 4><<<grid, lanes, shared, stream>>>(input, decomposition, count, blocks_per_part, partials, success, challenge_success); break;
        default: fold_blocks<packed, 8><<<grid, lanes, shared, stream>>>(input, decomposition, count, blocks_per_part, partials, success, challenge_success); break;
    }
}

__global__ void merge(const int64_t* partials, size_t count, size_t parts, int64_t* response, unsigned* success, const unsigned* challenge_success) {
    if (challenge_success && !*challenge_success) return;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        int64_t total = 0;
        for (size_t b = 0; b < parts; ++b) total += partials[b * count + i];
        if (total < INT32_MIN || total > INT32_MAX) atomicExch(success, 0u);
        response[i] = total;
    }
}

__global__ void begin(unsigned* success, const unsigned* challenge_success) {
    *success = !challenge_success || *challenge_success;
}

} // namespace

struct FoldResponsePlan {
    FoldResponseInput input;
    CommitDecomposition decomposition;
    size_t count;
    unsigned parts, blocks_per_part;
    int64_t* partials{};
};

cudaError_t prepare_fold_response(FoldResponsePlan** result, FoldResponseInput input) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    if (input.packed && !input.packed_bits) input.packed_bits = input.digit_bits;
    if (!input.source || !input.term_offsets || (!input.terms && input.term_count) ||
        !input.positions || !input.blocks || !input.live_coefficients ||
        input.degree < 32 || input.degree > 2048 || (input.degree & (input.degree - 1)) ||
        !input.digit_bits || input.digit_bits > 16 ||
        !input.digit_planes || (input.packed && input.packed_bits > 8) ||
        (input.centered_single && (input.packed || input.digit_planes != 1)) ||
        (input.onehot_k && (input.onehot_k != 16 || input.packed || input.centered_single
            || input.digit_planes != 1 || input.live_coefficients % input.onehot_k
            || input.term_count > INT32_MAX / 2)) ||
        input.digit_planes > (64 + input.digit_bits - 1) / input.digit_bits + 1)
        return cudaErrorInvalidValue;
    const size_t ring_size = size_t(input.positions) * input.degree;
    const size_t count = ring_size * input.digit_planes;
    if (input.blocks > SIZE_MAX / ring_size || input.live_coefficients > input.blocks * ring_size
        || (input.live_coefficients - 1) / ring_size + 1 != input.blocks
        || (input.packed && input.live_coefficients > SIZE_MAX / input.packed_bits)
        || count > SIZE_MAX / sizeof(int64_t))
        return cudaErrorInvalidValue;
    // A full response plane is large for the root. Limit its replication
    // across partitions while keeping the position/plane tiles independent.
    const auto max_parts = std::clamp<size_t>(partial_budget / (count * sizeof(int64_t)), 1, 65535);
    const unsigned blocks_per_part = std::max(minimum_blocks_per_part,
        unsigned((size_t(input.blocks) - 1) / max_parts + 1));
    const unsigned parts = (input.blocks - 1) / blocks_per_part + 1;
    const auto decomposition = input.packed && input.digit_planes == 1 ? CommitDecomposition{}
        : commit_decomposition(input.digit_planes, input.digit_bits);
    auto* plan = new (std::nothrow) FoldResponsePlan{input, decomposition, count, parts, blocks_per_part};
    if (!plan) return cudaErrorMemoryAllocation;
    const auto status = cudaMalloc(&plan->partials, count * parts * sizeof(int64_t));
    if (status == cudaSuccess) *result = plan;
    else free_fold_response(plan);
    return status;
}

size_t fold_response_coefficients(const FoldResponsePlan* plan) { return plan ? plan->count : 0; }

cudaError_t record_fold_response(const FoldResponsePlan* plan, int64_t* response, unsigned* success,
                                 cudaStream_t stream, const unsigned* challenge_success) {
    if (!plan || !response || !success) return cudaErrorInvalidValue;
    const unsigned blocks = unsigned(std::min<size_t>(max_blocks, (plan->count + threads - 1) / threads));
    const size_t entries = std::max(size_t(plan->input.blocks) + 1, size_t(plan->input.term_count));
    const unsigned checks = unsigned(std::min<size_t>(max_blocks, (entries + threads - 1) / threads));
    begin<<<1, 1, 0, stream>>>(success, challenge_success);
    validate_challenges<<<checks, threads, 0, stream>>>(plan->input, success, challenge_success);
    const auto& in = plan->input;
    const dim3 onehot_grid(std::min(max_blocks, in.positions), plan->parts);
    if (in.onehot_k && in.onehot_shift && !(in.onehot_shift % 16))
        fold_onehot_aligned<16><<<onehot_grid, in.degree / 16, onehot_ring_tile * (in.degree / 16), stream>>>(
            in, plan->count, plan->blocks_per_part, plan->partials, success, challenge_success);
    else if (in.onehot_k && in.onehot_shift && !(in.onehot_shift % 8))
        fold_onehot_aligned<8><<<onehot_grid, in.degree / 8, onehot_ring_tile * (in.degree / 16), stream>>>(
            in, plan->count, plan->blocks_per_part, plan->partials, success, challenge_success);
    else if (in.onehot_k)
        fold_onehot<<<onehot_grid, threads, in.degree * sizeof(unsigned), stream>>>(
            in, plan->count, plan->blocks_per_part, plan->partials, success, challenge_success);
    else if (plan->input.packed)
        launch_fold_blocks<true>(plan->input, plan->decomposition, plan->count,
                                  plan->parts, plan->blocks_per_part, plan->partials, success, stream, challenge_success);
    else
        launch_fold_blocks<false>(plan->input, plan->decomposition, plan->count,
                                   plan->parts, plan->blocks_per_part, plan->partials, success, stream, challenge_success);
    merge<<<blocks, threads, 0, stream>>>(plan->partials, plan->count, plan->parts, response, success, challenge_success);
    return cudaGetLastError();
}

void free_fold_response(FoldResponsePlan* plan) {
    if (!plan) return;
    if (plan->partials) cudaFree(plan->partials);
    delete plan;
}

} // namespace akita_cuda
