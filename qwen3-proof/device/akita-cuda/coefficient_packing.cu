#include "coefficient_packing.cuh"
#include "kernel_common.cuh"
#include "commitment_math.cuh"

#include <algorithm>
#include <new>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 256;
constexpr Ext one{1, 0};

struct Axes {
    unsigned packing, tail, position, block;
};

__device__ Ext basis(PackingInput input, unsigned start, unsigned bits, size_t index) {
    Ext weight = one;
    const unsigned live = start < input.variables ? min(input.variables - start, bits) : 0;
    for (unsigned bit = 0; bit < live; ++bit) {
        const unsigned i = start + bit;
        const auto coordinate = input.point[i];
        if ((index >> bit) & 1) weight = weight * coordinate;
        else if (!input.monomial) weight = weight * (one - coordinate);
    }
    return index >> live ? Ext{} : weight;
}

__global__ void axis_weights(PackingInput input, Axes axes, Ext* fused, Ext* tail, Ext* blocks) {
    if (input.prior_success && !*input.prior_success) return;
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned stride = input.degree / input.subring;
    if (index < size_t(input.positions) * stride)
        fused[index] = basis(input, 0, axes.packing, index % stride)
            * basis(input, axes.packing + axes.tail, axes.position, index / stride);
    if (index < input.subring) tail[index] = basis(input, axes.packing, axes.tail, index);
    if (index < input.blocks) blocks[index] = basis(input, axes.packing + axes.tail + axes.position, axes.block, index);
}

__device__ Ext subgroup_sum(Ext x) {
    return {warp_field_sum(0xffffffff, x.c0), warp_field_sum(0xffffffff, x.c1)};
}

__device__ Ext reduce_block(Ext x, Ext* sums) {
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    x = subgroup_sum(x);
    if (!lane) sums[warp] = x;
    __syncthreads();
    if (!warp) return subgroup_sum(lane < blockDim.x / 32 ? sums[lane] : Ext{});
    return {};
}

template<bool packed, bool onehot = false>
__global__ void produce(PackingInput input, const Ext* weights, const Ext* tail, const Ext* blocks,
                         uint64_t* partials, Ext* opening) {
    if (input.prior_success && !*input.prior_success) return;
    const unsigned stride = input.degree / input.subring;
    const size_t live_positions = (input.live - 1) / input.degree + 1;
    const Stage1Input source{static_cast<const uint8_t*>(input.source), nullptr, nullptr, input.live, input.digit_bits, 0, 0};
    __shared__ Ext sums[threads / 32];
    for (size_t block = blockIdx.x; block < input.blocks; block += gridDim.x) {
        const size_t first = block * input.positions;
        const unsigned live = unsigned(min(size_t(input.positions), live_positions - first));
        Ext scalar{};
        for (unsigned c = threadIdx.x; c < input.subring; c += threads) {
            DotProduct low{}, high{};
            Ext sparse{};
            for (unsigned p = 0; p < live; ++p) {
                const size_t start = (first + p) * input.degree + c * stride;
                if constexpr (onehot) {
                    const size_t end = min(start + stride, input.live);
                    const auto* indices = static_cast<const uint8_t*>(input.source);
                    for (size_t base = start & ~size_t{15}; base < end; base += 16) {
                        const unsigned index = indices[base / 16];
                        const size_t selected = base + index;
                        if (index < 16 && selected >= start && selected < end)
                            sparse = sparse + weights[p * stride + selected - start];
                    }
                } else for (unsigned j = 0; j < stride; ++j) {
                    const size_t i = start + j;
                    uint64_t value;
                    if constexpr (packed) value = signed_digit(read_digit(source, i)).c0;
                    else value = i < input.live ? static_cast<const uint64_t*>(input.source)[i] : 0;
                    const auto w = weights[p * stride + j];
                    low.accumulate(value, w.c0);
                    high.accumulate(value, w.c1);
                }
            }
            const Ext value = onehot ? sparse : Ext{low.value(), high.value()};
            const size_t offset = 2 * block * input.subring + c;
            partials[offset] = value.c0;
            partials[offset + input.subring] = value.c1;
            scalar = scalar + value * tail[c];
        }
        scalar = reduce_block(scalar, sums);
        if (!threadIdx.x) opening[block] = scalar * blocks[block];
        __syncthreads();
    }
}

// Consecutive threads read consecutive one-hot groups. Divide the ring
// positions among all warps, then combine each subring coefficient once.
template<unsigned Subring, unsigned Stride>
__global__ void produce_onehot(PackingInput input, const Ext* weights, const Ext* tail,
                               const Ext* blocks, uint64_t* partials, Ext* opening) {
    if (input.prior_success && !*input.prior_success) return;
    constexpr unsigned positions_per_step = threads / Subring;
    const unsigned c = threadIdx.x % Subring;
    const unsigned lane = threadIdx.x / Subring;
    const auto* indices = static_cast<const uint8_t*>(input.source);
    const size_t live_positions = (input.live - 1) / input.degree + 1;
    __shared__ Ext lanes[threads];
    __shared__ Ext sums[threads / 32];
    for (size_t block = blockIdx.x; block < input.blocks; block += gridDim.x) {
        const size_t first = block * input.positions;
        const unsigned live = unsigned(min(size_t(input.positions), live_positions - first));
        Ext sum{};
        for (unsigned p = lane; p < live; p += positions_per_step) {
            const size_t start = (first + p) * input.degree + c * Stride;
            if (start >= input.live) continue;
            const unsigned choice = indices[start / 16] - unsigned(start % 16);
            if (choice < Stride) sum = sum + weights[p * Stride + choice];
        }
        lanes[threadIdx.x] = sum;
        __syncthreads();
        Ext scalar{};
        if (!lane) {
            #pragma unroll
            for (unsigned i = 1; i < positions_per_step; ++i) sum = sum + lanes[i * Subring + c];
            const size_t offset = 2 * block * Subring + c;
            partials[offset] = sum.c0;
            partials[offset + Subring] = sum.c1;
            scalar = sum * tail[c];
        }
        scalar = reduce_block(scalar, sums);
        if (!threadIdx.x) opening[block] = scalar * blocks[block];
        __syncthreads();
    }
}

__global__ void produce_dense(PackingInput input, unsigned lanes, const Ext* weights, const Ext* tail,
                               const Ext* blocks, uint64_t* partials, Ext* opening) {
    if (input.prior_success && !*input.prior_success) return;
    const unsigned stride = input.degree / input.subring;
    const unsigned c = blockIdx.y * (blockDim.x / lanes) + threadIdx.x / lanes;
    const unsigned lane = threadIdx.x % lanes;
    const auto* source = static_cast<const uint64_t*>(input.source);
    const size_t live_positions = (input.live - 1) / input.degree + 1;
    __shared__ Ext sums[threads / 32];
    for (size_t block = blockIdx.x; block < input.blocks; block += gridDim.x) {
        DotProduct low{}, high{};
        if (c < input.subring) {
            const size_t first = block * input.positions;
            const unsigned live = unsigned(min(size_t(input.positions), live_positions - first));
            for (unsigned p = 0; p < live; ++p) {
                const size_t start = (first + p) * input.degree + c * stride;
                for (unsigned j = lane; j < stride; j += lanes) {
                    const size_t i = start + j;
                    const uint64_t value = i < input.live ? source[i] : 0;
                    const auto w = weights[p * stride + j];
                    low.accumulate(value, w.c0);
                    high.accumulate(value, w.c1);
                }
            }
        }
        Ext value{low.value(), high.value()};
        for (unsigned step = lanes / 2; step; step /= 2) {
            const Ext other{__shfl_down_sync(0xffffffffu, value.c0, step, lanes),
                            __shfl_down_sync(0xffffffffu, value.c1, step, lanes)};
            value = value + other;
        }
        Ext scalar{};
        if (!lane && c < input.subring) {
            const size_t offset = 2 * block * input.subring + c;
            partials[offset] = value.c0;
            partials[offset + input.subring] = value.c1;
            scalar = value * tail[c];
        }
        scalar = reduce_block(scalar, sums);
        if (!threadIdx.x) opening[block * gridDim.y + blockIdx.y] = scalar * blocks[block];
        __syncthreads();
    }
}

__global__ void publish(PackingInput input, const Ext* parts, size_t count, Ext* opening, unsigned* success) {
    if (input.prior_success && !*input.prior_success) {
        if (!threadIdx.x) *success = 0;
        return;
    }
    __shared__ Ext sums[threads / 32];
    Ext total{};
    for (size_t i = threadIdx.x; i < count; i += blockDim.x) total = total + parts[i];
    total = reduce_block(total, sums);
    if (!threadIdx.x) {
        *opening = total;
        *success = 1;
    }
}

__device__ uint64_t scale(uint64_t x, int coefficient) {
    const uint64_t mag = coefficient == 1 || coefficient == -1 ? x : add(x, x);
    return coefficient < 0 ? sub(0, mag) : mag;
}

__global__ void product(const uint64_t* partials, const FoldTerm* terms, unsigned weight,
                         unsigned subring, unsigned stride, unsigned blocks, const unsigned* accepted,
                         Ext* output) {
    if (!*accepted) return;
    const unsigned width = 2 * subring;
    const unsigned first = blockIdx.y * 32;
    const unsigned end = min(blocks, first + 32);
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < width; i += gridDim.x * blockDim.x) {
        const unsigned c = i % subring;
        const unsigned plane = i - c;
        uint64_t low = 0, high = 0;
        for (unsigned block = first; block < end; ++block)
            for (unsigned t = 0; t < weight; ++t) {
                const auto term = terms[size_t(block) * weight + t];
                const unsigned shift = term.position / stride;
                const auto x = partials[size_t(block) * width + plane + ((c - shift) & (subring - 1))];
                const auto term_value = scale(x, term.coefficient);
                if (c < shift) high = add(high, term_value);
                else low = add(low, term_value);
            }
        output[size_t(blockIdx.y) * width + i] = {sub(low, high), high};
    }
}

__global__ void finish_product(const Ext* scratch, unsigned width, unsigned parts, const unsigned* accepted,
                                uint64_t* reduced, uint64_t* quotient) {
    if (!*accepted) return;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    Ext sum{};
    for (unsigned part = 0; part < parts; ++part) sum = sum + scratch[size_t(part) * width + i];
    reduced[i] = sum.c0;
    quotient[i] = sum.c1;
}

__global__ void unpack_digits(const uint64_t* partials, size_t count, unsigned degree, unsigned planes,
                              CommitDecomposition decomposition, const unsigned* success, int8_t* output) {
    if (!*success) return;
    const unsigned row_stride = degree * planes;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += size_t(gridDim.x) * blockDim.x) {
        const size_t row = i / row_stride;
        const unsigned digit = (i % row_stride) / degree;
        output[i] = commit_digit(partials[row * degree + i % degree], digit, decomposition);
    }
}

} // namespace

struct PackingPlan {
    PackingInput input;
    Axes axes;
    uint64_t* partials;
    Ext* opening;
    unsigned* success;
    unsigned dense_lanes{}, tiles{1};
    Ext* weights{}, *tail{}, *blocks{}, *partial_opening{}, *folded{};
};

PackingWeights packing_weights(const PackingPlan* plan) {
    return plan ? PackingWeights{plan->weights, plan->tail, plan->blocks} : PackingWeights{};
}

size_t packing_digit_count(const PackingPlan* plan, unsigned digit_planes) {
    return plan ? size_t(plan->input.blocks) * 2 * plan->input.subring * digit_planes : 0;
}

cudaError_t prepare_packing(PackingPlan** out, PackingInput input, uint64_t* partials,
                            Ext* opening, unsigned* success) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (!input.source || !input.point || !partials || !opening || !success || !input.live || !input.variables ||
        input.variables > (input.onehot_k ? 35u : 32u) || input.live > (size_t{1} << input.variables)
        || input.degree < 32 || input.degree > 2048 || (input.degree & (input.degree - 1))
        || !input.subring || input.subring > input.degree || (input.subring & (input.subring - 1))
        || !input.positions || (input.positions & (input.positions - 1)) || !input.blocks
        || input.blocks > 32 * 65535 || input.digit_bits > 8
        || (input.onehot_k && (input.onehot_k != 16 || input.digit_bits || input.live % input.onehot_k)))
        return cudaErrorInvalidValue;
    const size_t span = size_t(input.positions) * input.degree;
    if ((input.live - 1) / span + 1 != input.blocks || span / input.subring > SIZE_MAX / sizeof(Ext))
        return cudaErrorInvalidValue;
    Axes axes{unsigned(__builtin_ctz(input.degree / input.subring)), unsigned(__builtin_ctz(input.subring)),
        unsigned(__builtin_ctz(input.positions)), 0};
    for (unsigned rest = input.blocks - 1; rest; rest >>= 1) ++axes.block;
    if (input.variables > axes.packing + axes.tail + axes.position + axes.block) return cudaErrorInvalidValue;
    auto* plan = new (std::nothrow) PackingPlan{input, axes, partials, opening, success};
    if (!plan) return cudaErrorMemoryAllocation;
    const unsigned stride = input.degree / input.subring;
    if (!input.onehot_k && !input.digit_bits && stride >= 8) {
        plan->dense_lanes = std::min(32u, stride);
        const unsigned per_tile = threads / plan->dense_lanes;
        plan->tiles = (input.subring - 1) / per_tile + 1;
    }
    auto status = cudaMalloc(&plan->weights, span / input.subring * sizeof(Ext));
    if (status == cudaSuccess) status = cudaMalloc(&plan->tail, input.subring * sizeof(Ext));
    if (status == cudaSuccess) status = cudaMalloc(&plan->blocks, input.blocks * sizeof(Ext));
    if (status == cudaSuccess)
        status = cudaMalloc(&plan->partial_opening, size_t(input.blocks) * plan->tiles * sizeof(Ext));
    if (status == cudaSuccess) status = cudaMalloc(&plan->folded, size_t((input.blocks - 1) / 32 + 1) * 2 * input.subring * sizeof(Ext));
    if (status == cudaSuccess) *out = plan;
    else free_packing(plan);
    return status;
}

cudaError_t record_packing(const PackingPlan* plan, cudaStream_t stream) {
    if (!plan) return cudaErrorInvalidValue;
    const auto input = plan->input;
    const size_t count = std::max({size_t(input.positions) * (input.degree / input.subring),
                                    size_t(input.subring), size_t(input.blocks)});
    axis_weights<<<(count + threads - 1) / threads, threads, 0, stream>>>(input, plan->axes, plan->weights, plan->tail, plan->blocks);
    const auto blocks = std::min(65535u, input.blocks);
    const unsigned stride = input.degree / input.subring;
    if (input.onehot_k && input.subring == 64 && stride == 16)
        produce_onehot<64, 16><<<blocks, threads, 0, stream>>>(input, plan->weights,
            plan->tail, plan->blocks, plan->partials, plan->partial_opening);
    else if (input.onehot_k && input.subring == 128 && stride == 8)
        produce_onehot<128, 8><<<blocks, threads, 0, stream>>>(input, plan->weights,
            plan->tail, plan->blocks, plan->partials, plan->partial_opening);
    else if (input.onehot_k) produce<false, true><<<blocks, threads, 0, stream>>>(input, plan->weights,
        plan->tail, plan->blocks, plan->partials, plan->partial_opening);
    else if (input.digit_bits) produce<true><<<blocks, threads, 0, stream>>>(input, plan->weights, plan->tail, plan->blocks,
        plan->partials, plan->partial_opening);
    else if (plan->dense_lanes) produce_dense<<<dim3(blocks, plan->tiles), threads, 0, stream>>>(
        input, plan->dense_lanes, plan->weights, plan->tail, plan->blocks, plan->partials, plan->partial_opening);
    else produce<false><<<blocks, threads, 0, stream>>>(input, plan->weights, plan->tail, plan->blocks,
        plan->partials, plan->partial_opening);
    publish<<<1, threads, 0, stream>>>(input, plan->partial_opening, size_t(input.blocks) * plan->tiles,
        plan->opening, plan->success);
    return cudaGetLastError();
}

cudaError_t record_packing_fold(const PackingPlan* plan, const FoldTerm* terms, unsigned weight,
                                 const unsigned* accepted, uint64_t* reduced, uint64_t* quotient, cudaStream_t stream) {
    if (!plan || !terms || !weight || !accepted || !reduced || !quotient || reduced == quotient)
        return cudaErrorInvalidValue;
    const auto input = plan->input;
    const unsigned parts = (input.blocks - 1) / 32 + 1;
    const unsigned tiles = (2 * input.subring + threads - 1) / threads;
    product<<<dim3(tiles, parts), threads, 0, stream>>>(plan->partials, terms, weight, input.subring,
        input.degree / input.subring, input.blocks, accepted, plan->folded);
    finish_product<<<tiles, threads, 0, stream>>>(plan->folded, 2 * input.subring, parts, accepted, reduced, quotient);
    return cudaGetLastError();
}

cudaError_t record_packing_digits(const PackingPlan* plan, unsigned degree, unsigned digit_planes,
                                   unsigned digit_bits, int8_t* output, cudaStream_t stream) {
    if (!plan || !degree || (degree & (degree - 1)) || (2 * plan->input.subring) % degree ||
        !digit_bits || digit_bits > 8 || !digit_planes || digit_planes > (64 + digit_bits - 1) / digit_bits ||
        !output) return cudaErrorInvalidValue;
    const size_t count = size_t(plan->input.blocks) * 2 * plan->input.subring * digit_planes;
    const unsigned grid = unsigned(std::min<size_t>(65535, (count + threads - 1) / threads));
    unpack_digits<<<grid, threads, 0, stream>>>(plan->partials, count, degree, digit_planes,
        commit_decomposition(digit_planes, digit_bits), plan->success, output);
    return cudaGetLastError();
}

void free_packing(PackingPlan* plan) {
    if (!plan) return;
    cudaFree(plan->weights);
    cudaFree(plan->tail);
    cudaFree(plan->blocks);
    cudaFree(plan->partial_opening);
    cudaFree(plan->folded);
    delete plan;
}

} // namespace akita_cuda
