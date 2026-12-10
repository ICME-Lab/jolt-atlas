#include "round.cuh"
#include "duplex.cuh"
#include "proof_wire.cuh"

#include <limits>

namespace qwen_cuda {
namespace {

constexpr unsigned threads = 128;
constexpr unsigned warp = 32;
constexpr unsigned warps = threads / warp;
constexpr size_t max_blocks = 4096;

__device__ uint64_t warp_add(uint64_t value) {
    for (unsigned step = warp / 2; step != 0; step /= 2) {
        const uint64_t other = __shfl_down_sync(0xffffffffu, value, step);
        value = akita_cuda::add(value, other);
    }
    return value;
}

__device__ Ext warp_sum(Ext value) {
    return {warp_add(value.c0), warp_add(value.c1)};
}

__device__ RoundSums block_sum(RoundSums value, RoundSums* shared) {
    const unsigned lane = threadIdx.x % warp;
    const unsigned w = threadIdx.x / warp;
    const RoundSums result{
        warp_sum(value.at_zero), warp_sum(value.leading), warp_sum(value.at_one)
    };
    if (lane == 0) shared[w] = result;
    __syncthreads();
    const RoundSums part = threadIdx.x < warps ? shared[lane] : RoundSums{};
    if (w == 0) return {warp_sum(part.at_zero), warp_sum(part.leading), warp_sum(part.at_one)};
    return {};
}

__device__ void publish(RoundSums sum, const RoundInput& input, RoundOutput output) {
    const unsigned lane = threadIdx.x;
    RoundSamples message{};
    if (lane == 0) {
        message = compress(sum, *input.claim, *input.eq_zero, *input.eq_one);
        *output.samples = message;
    }
    if (!output.transcript) return;
    const unsigned count = output.cubic ? 3 : 2;
    const Ext values[]{message.at_zero, message.at_two, message.at_three};
    const uint64_t words[]{values[0].c0, values[0].c1, values[1].c0, values[1].c1,
                           values[2].c0, values[2].c1};
    uint64_t input_word = 0;
    for (unsigned i = 0; i < 2 * count; ++i) {
        const uint64_t word = akita_cuda::lane_word(words[i], 0);
        if (lane == i) input_word = word;
    }
    akita_cuda::DuplexWarp transcript(*output.transcript);
    transcript.absorb_words(input_word, 2 * count);
    Ext challenge{};
    const bool accepted = transcript.challenge(challenge);
    transcript.store(*output.transcript);
    if (lane == 0) {
        for (unsigned i = 0; i < count; ++i) {
            akita_cuda::encode_extension(output.proof + 16 * i, values[i]);
        }
        *output.success &= unsigned(accepted);
        *output.challenge = challenge;
        *output.next_claim = evaluate(message, *input.claim, challenge, output.cubic);
    }
}

__global__ void partial(RoundInput input, size_t low_tiles, RoundSums* output,
                        RoundOutput result) {
    __shared__ RoundSums shared[warps];
    const bool need_one = is_zero(*input.eq_one);
    const size_t first_high = blockIdx.x / low_tiles;
    const size_t high_step = gridDim.x / low_tiles;
    const size_t first_low = (blockIdx.x % low_tiles) * threads + threadIdx.x;
    const size_t low_step = low_tiles * threads;
    ProductSum total_zero, total_leading, total_one;
    for (size_t high = first_high; high < input.high_count; high += high_step) {
        ProductSum inner_zero, inner_leading, inner_one;
        for (size_t low = first_low; low < input.low_count; low += low_step) {
            const size_t start = (high * input.low_count + low) * input.units;
            RoundProducts products;
            for (size_t row = start; row < start + input.units; ++row) {
                for (unsigned term = 0; term < input.term_count; ++term) {
                    const Term t = input.terms[term];
                    const Column a = input.columns[t.left];
                    const Column b = input.columns[t.right];
                    products.add(t.coefficient, a.at(2 * row), a.at(2 * row + 1),
                                 b.at(2 * row), b.at(2 * row + 1), need_one);
                }
            }
            const RoundSums sums = products.value();
            const Ext weight = input.low_eq[low];
            inner_zero.add(weight, sums.at_zero);
            inner_leading.add(weight, sums.leading);
            if (need_one) inner_one.add(weight, sums.at_one);
        }
        const RoundSums subtotal = block_sum(
            {inner_zero.value(), inner_leading.value(), inner_one.value()}, shared);
        if (threadIdx.x == 0) {
            const Ext weight = input.high_eq[high];
            total_zero.add(weight, subtotal.at_zero);
            total_leading.add(weight, subtotal.leading);
            if (need_one) total_one.add(weight, subtotal.at_one);
        }
        // Keep the previous warp's reads of shared partials ahead of reuse.
        __syncthreads();
    }
    const RoundSums sum{total_zero.value(), total_leading.value(), total_one.value()};
    if (gridDim.x == 1) {
        if (threadIdx.x < warp) publish(sum, input, result);
    } else if (threadIdx.x == 0) {
        output[blockIdx.x] = sum;
    }
}

__global__ void finish(RoundInput input, const RoundSums* parts, unsigned count,
                       RoundOutput result) {
    __shared__ RoundSums shared[warps];
    RoundSums sum{};
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x) sum = sum + parts[i];
    const RoundSums total = block_sum(sum, shared);
    if (threadIdx.x < warp) publish(total, input, result);
}

__global__ void fold_column(Column column, const Ext* challenge, size_t pairs, Ext* output) {
    for (size_t row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         row < pairs; row += size_t(gridDim.x) * blockDim.x) {
        output[row] = akita_cuda::fold(column.at(2 * row), column.at(2 * row + 1), *challenge);
    }
}

size_t ceil_tiles(size_t count) {
    return count / threads + (count % threads != 0);
}

size_t low_tiles(const RoundInput& input, size_t high_tiles) {
    const size_t limit = max_blocks / high_tiles;
    const size_t tiles = ceil_tiles(input.low_count);
    return tiles < limit ? tiles : limit;
}

} // namespace

size_t round_scratch(const RoundInput& input) {
    if (!input.low_count || !input.high_count || !input.units) return 0;
    constexpr size_t max = std::numeric_limits<size_t>::max();
    if (input.high_count > max / input.low_count) return 0;
    const size_t weights = input.high_count * input.low_count;
    if (input.units > max / 2 / weights) return 0;
    const size_t high = input.high_count < max_blocks ? input.high_count : max_blocks;
    return high * low_tiles(input, high);
}

cudaError_t record_round(const RoundInput& input, RoundSums* scratch,
                         RoundOutput output, cudaStream_t stream) {
    const auto blocks = static_cast<unsigned>(round_scratch(input));
    if (!blocks || !input.term_count || !input.columns || !input.terms || !input.low_eq ||
        !input.high_eq || !input.eq_zero || !input.eq_one || !input.claim || !scratch || !output.samples ||
        (output.transcript && (!output.proof || !output.challenge || !output.next_claim || !output.success))) {
        return cudaErrorInvalidValue;
    }
    const size_t high = input.high_count < max_blocks ? input.high_count : max_blocks;
    partial<<<blocks, threads, 0, stream>>>(input, low_tiles(input, high), scratch, output);
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess || blocks == 1) return status;
    finish<<<1, threads, 0, stream>>>(input, scratch, blocks, output);
    return cudaPeekAtLastError();
}

cudaError_t record_fold(Column column, const Ext* challenge, size_t pairs,
                        Ext* output, cudaStream_t stream) {
    if (!pairs || pairs > std::numeric_limits<size_t>::max() / 2 || !challenge || !output ||
        output == column.extension) {
        return cudaErrorInvalidValue;
    }
    const size_t tiles = ceil_tiles(pairs);
    const auto blocks = static_cast<unsigned>(tiles < max_blocks ? tiles : max_blocks);
    fold_column<<<blocks, threads, 0, stream>>>(column, challenge, pairs, output);
    return cudaPeekAtLastError();
}

} // namespace qwen_cuda
