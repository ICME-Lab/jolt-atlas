#include "duplex.cuh"
#include "stage2_math.cuh"

#include <algorithm>
#include <new>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 256;
constexpr unsigned tail_entries = 2 * threads;

struct State {
    Ext claim, prefix, challenge;
    Duplex transcript;
    bool valid;
};

__device__ int read_digit(Stage2Input input, size_t index) {
    if (index >= input.live_digits) return 0;
    const size_t bit = index * input.digit_bits;
    const unsigned shift = bit % 8;
    unsigned word = input.digits[bit / 8];
    if (shift + input.digit_bits > 8) word |= unsigned(input.digits[bit / 8 + 1]) << 8;
    const unsigned mask = (1u << input.digit_bits) - 1;
    const unsigned sign = 1u << (input.digit_bits - 1);
    const unsigned digit = (word >> shift) & mask;
    return int(digit ^ sign) - int(sign);
}

__device__ Ext eq_coordinate(Ext t, Ext x) {
    return one - t + (t + t - one) * x;
}

__device__ Ext eq_table(const Ext* point, unsigned bits, size_t index) {
    Ext weight = one;
    for (unsigned bit = 0; bit < bits; ++bit) {
        const Ext r = point[bit];
        weight = weight * ((index >> bit & 1) ? r : one - r);
    }
    return weight;
}

__global__ void make_eq_tables(const Ext* point, unsigned low_bits, unsigned high_bits,
                               Ext* low, Ext* high) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < (size_t{1} << low_bits)) low[i] = eq_table(point, low_bits, i);
    if (i < (size_t{1} << high_bits)) high[i] = eq_table(point + low_bits, high_bits, i);
}

__device__ Ext shuffle_down(Ext value, unsigned step) {
    return {__shfl_down_sync(0xffffffffu, value.c0, step),
            __shfl_down_sync(0xffffffffu, value.c1, step)};
}

__device__ Partial warp_sum(Partial a) {
    for (unsigned step = 16; step; step >>= 1) {
        a = a + Partial{shuffle_down(a.range_one, step), shuffle_down(a.range_linear, step),
                        shuffle_down(a.range_quadratic, step), shuffle_down(a.relation_one, step),
                        shuffle_down(a.relation_quadratic, step)};
    }
    return a;
}

// The result is valid in lane zero. Every thread in the block must participate.
__device__ Partial block_sum(Partial a, Partial* shared) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned warp = threadIdx.x / 32;
    a = warp_sum(a);
    if (lane == 0) shared[warp] = a;
    __syncthreads();
    if (warp == 0) a = warp_sum(lane < threads / 32 ? shared[lane] : Partial{});
    return a;
}

__global__ void initialize(Stage2Input input, Stage2Output output, State* state) {
    const unsigned lane = threadIdx.x;
    const Ext claim = *input.input_claim;
    DuplexWarp transcript(*input.transcript);
    transcript.absorb_words(lane == 0 ? claim.c0 : claim.c1, 2);
    transcript.store(state->transcript);
    if (lane == 0) {
        state->claim = claim;
        state->prefix = *input.gamma;
        state->valid = true;
        *output.success = 0;
    }
}

template <bool first, bool packed>
__global__ void evaluate_round(Stage2Input input, const State* state, const Values* source,
                               Values* destination, const Ext* low, const Ext* high,
                               Partial* blocks) {
    const size_t index = size_t(blockIdx.x) * threads + threadIdx.x;
    const Ext weight = low[threadIdx.x];
    Partial partial;
    if constexpr (first) {
        const size_t pos = 2 * index;
        partial = digit_terms(read_digit(input, pos), read_digit(input, pos + 1),
                              input.linear_weight[pos], input.linear_weight[pos + 1], weight);
    } else {
        const size_t pos = 4 * index;
        Values left, right;
        if constexpr (packed) {
            const Values a{signed_digit(read_digit(input, pos)), input.linear_weight[pos]};
            const Values b{signed_digit(read_digit(input, pos + 1)), input.linear_weight[pos + 1]};
            const Values c{signed_digit(read_digit(input, pos + 2)), input.linear_weight[pos + 2]};
            const Values d{signed_digit(read_digit(input, pos + 3)), input.linear_weight[pos + 3]};
            left = fold_values(a, b, state->challenge);
            right = fold_values(c, d, state->challenge);
        } else {
            left = fold_values(source[pos], source[pos + 1], state->challenge);
            right = fold_values(source[pos + 2], source[pos + 3], state->challenge);
        }
        destination[2 * index] = left;
        destination[2 * index + 1] = right;
        partial = pair_terms(left, right, weight);
    }
    __shared__ Partial shared[threads / 32];
    partial = block_sum(partial, shared);
    if (threadIdx.x == 0) {
        const Ext outer = high[blockIdx.x];
        partial.range_one = partial.range_one * outer;
        partial.range_linear = partial.range_linear * outer;
        partial.range_quadratic = partial.range_quadratic * outer;
        blocks[blockIdx.x] = partial;
    }
}

__global__ void reduce_blocks(const Partial* input, unsigned count, Partial* output) {
    const unsigned i = blockIdx.x * threads + threadIdx.x;
    __shared__ Partial shared[threads / 32];
    const Partial sum = block_sum(i < count ? input[i] : Partial{}, shared);
    if (threadIdx.x == 0) output[blockIdx.x] = sum;
}

__device__ void emit_round(Partial sum, Ext tau, unsigned round, State* state, Stage2Output output) {
    // Only the first warp enters. Broadcast the six canonical proof words
    // from lane zero before overwriting the duplex rate.
    Round message{};
    Ext linear{};
    if (threadIdx.x == 0) {
        const Coefficients poly = coefficients(sum, state->claim, state->prefix, tau);
        message = {poly.constant, poly.quadratic, poly.cubic};
        linear = poly.linear;
        output.messages[round] = message;
    }
    const unsigned lane = threadIdx.x;
    const uint64_t words[6] = {message.constant.c0, message.constant.c1,
                              message.quadratic.c0, message.quadratic.c1,
                              message.cubic.c0, message.cubic.c1};
    uint64_t input_word = 0;
    #pragma unroll
    for (unsigned i = 0; i < 6; ++i) {
        const uint64_t broadcast = lane_word(words[i], 0);
        if (lane == i) input_word = broadcast;
    }
    DuplexWarp transcript(state->transcript);
    transcript.absorb_words(input_word, 6);
    Ext r;
    const bool accepted = transcript.challenge(r);
    transcript.store(state->transcript);
    if (lane == 0) {
        state->valid = state->valid && accepted;
        state->challenge = r;
        state->claim = message.constant + r * (linear + r * (message.quadratic + r * message.cubic));
        state->prefix = state->prefix * eq_coordinate(tau, r);
        output.challenges[round] = r;
    }
}

__global__ void finish_round(const Partial* blocks, unsigned count, const Ext* tau,
                             unsigned round, State* state, Stage2Output output) {
    __shared__ Partial shared[threads / 32];
    const unsigned i = threadIdx.x;
    const Partial sum = block_sum(i < count ? blocks[i] : Partial{}, shared);
    if (i < 32) emit_round(sum, tau[round], round, state, output);
}

__global__ void tail(Stage2Input input, Stage2Output output, State* state, unsigned start,
                     const Values* source) {
    __shared__ Values table[tail_entries];
    __shared__ Partial shared[threads / 32];
    const unsigned i = threadIdx.x;
    unsigned remaining = input.variables - start;
    unsigned size = 1u << remaining;
    if (i < size / 2) {
        if (start == 0) {
            for (unsigned j = 2 * i; j < 2 * i + 2; ++j) {
                table[j] = {signed_digit(read_digit(input, j)), input.linear_weight[j]};
            }
        } else {
            const size_t pos = size_t(i) * 4;
            if (start == 1) {
                Values v[4];
                for (unsigned j = 0; j < 4; ++j) {
                    v[j] = {signed_digit(read_digit(input, pos + j)), input.linear_weight[pos + j]};
                }
                table[2 * i] = fold_values(v[0], v[1], state->challenge);
                table[2 * i + 1] = fold_values(v[2], v[3], state->challenge);
            } else {
                table[2 * i] = fold_values(source[pos], source[pos + 1], state->challenge);
                table[2 * i + 1] = fold_values(source[pos + 2], source[pos + 3], state->challenge);
            }
        }
    }
    __syncthreads();

    for (unsigned round = start; round < input.variables; ++round) {
        Partial local{};
        if (i < size / 2) {
            local = pair_terms(table[2 * i], table[2 * i + 1],
                               eq_table(input.equality_point + round + 1, remaining - 1, i));
        }
        const Partial sum = block_sum(local, shared);
        if (i < 32) emit_round(sum, input.equality_point[round], round, state, output);
        __syncthreads();
        Values folded{};
        if (i < size / 2) folded = fold_values(table[2 * i], table[2 * i + 1], state->challenge);
        __syncthreads();
        if (i < size / 2) table[i] = folded;
        __syncthreads();
        size /= 2;
        --remaining;
    }
    if (i < 32) {
        DuplexWarp transcript(state->transcript);
        transcript.store(*output.transcript);
    }
    if (i == 0) {
        const Values v = table[0];
        const Ext expected = state->prefix * (v.witness * (v.witness + one)) + v.witness * v.weight;
        *output.witness_evaluation = v.witness;
        *output.output_claim = state->claim;
        *output.success = state->valid && expected.c0 == state->claim.c0
                         && expected.c1 == state->claim.c1;
    }
}

}  // namespace

struct Stage2Plan {
    cudaGraphExec_t graph{};
    State* state{};
    Values* values[2]{};
    Partial* partials[2]{};
    Ext* low{};
    Ext* high{};
};

void free_stage2(Stage2Plan* plan) {
    if (!plan) return;
    if (plan->graph) cudaGraphExecDestroy(plan->graph);
    for (auto* p : plan->values) if (p) cudaFree(p);
    for (auto* p : plan->partials) if (p) cudaFree(p);
    if (plan->state) cudaFree(plan->state);
    if (plan->low) cudaFree(plan->low);
    if (plan->high) cudaFree(plan->high);
    delete plan;
}

namespace {

template <typename T>
cudaError_t allocate(T*& pointer, size_t count) {
    return cudaMalloc(reinterpret_cast<void**>(&pointer), count * sizeof(T));
}

cudaError_t prepare(Stage2Plan& plan, Stage2Input input) {
    cudaError_t status = allocate(plan.state, 1);
    const size_t size = size_t{1} << input.variables;
    if (status != cudaSuccess || size <= tail_entries) return status;
    const size_t blocks = size / (2 * threads);
    if ((status = allocate(plan.low, threads)) != cudaSuccess ||
        (status = allocate(plan.high, blocks)) != cudaSuccess ||
        (status = allocate(plan.partials[0], blocks)) != cudaSuccess) return status;
    if (blocks > threads) {
        status = allocate(plan.partials[1], (blocks + threads - 1) / threads);
        if (status != cudaSuccess) return status;
    }
    if (size / 2 > tail_entries) {
        status = allocate(plan.values[0], size / 2);
        if (status != cudaSuccess) return status;
    }
    if (size / 4 > tail_entries) status = allocate(plan.values[1], size / 4);
    return status;
}

cudaError_t capture(Stage2Plan& plan, Stage2Input input, Stage2Output output, cudaStream_t stream) {
    cudaError_t status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (status != cudaSuccess) return status;
    initialize<<<1, 32, 0, stream>>>(input, output, plan.state);
    unsigned round = 0;
    const Values* source = nullptr;
    for (unsigned bits = input.variables; bits > 9; --bits, ++round) {
        const unsigned blocks = 1u << (bits - 9);
        const unsigned grid = (std::max(blocks, threads) + threads - 1) / threads;
        make_eq_tables<<<grid, threads, 0, stream>>>(input.equality_point + round + 1,
                                                    8, bits - 9, plan.low, plan.high);
        if (round == 0) {
            evaluate_round<true, false><<<blocks, threads, 0, stream>>>(
                input, plan.state, nullptr, nullptr, plan.low, plan.high, plan.partials[0]);
        } else {
            Values* next = plan.values[(round - 1) % 2];
            if (round == 1) {
                evaluate_round<false, true><<<blocks, threads, 0, stream>>>(
                    input, plan.state, nullptr, next, plan.low, plan.high, plan.partials[0]);
            } else {
                evaluate_round<false, false><<<blocks, threads, 0, stream>>>(
                    input, plan.state, source, next, plan.low, plan.high, plan.partials[0]);
            }
            source = next;
        }

        unsigned from = 0;
        unsigned count = blocks;
        while (count > threads) {
            const unsigned next = (count + threads - 1) / threads;
            reduce_blocks<<<next, threads, 0, stream>>>(plan.partials[from], count,
                                                         plan.partials[1 - from]);
            count = next;
            from = 1 - from;
        }
        finish_round<<<1, threads, 0, stream>>>(plan.partials[from], count, input.equality_point,
                                                 round, plan.state, output);
    }
    tail<<<1, threads, 0, stream>>>(input, output, plan.state, round, source);
    const cudaError_t launch_status = cudaGetLastError();
    cudaGraph_t graph = nullptr;
    status = cudaStreamEndCapture(stream, &graph);
    if (launch_status != cudaSuccess) status = launch_status;
    if (status == cudaSuccess) status = cudaGraphInstantiate(&plan.graph, graph, 0);
    if (graph) cudaGraphDestroy(graph);
    return status;
}

}  // namespace

cudaError_t build_stage2(Stage2Plan** result, Stage2Input input, Stage2Output output) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    if (input.variables == 0 || input.variables > 32 || input.digit_bits == 0 ||
        input.digit_bits > 8 || input.live_digits > (size_t{1} << input.variables) ||
        (input.live_digits && !input.digits) || !input.linear_weight || !input.equality_point ||
        !input.transcript || !input.input_claim || !input.gamma || !output.messages ||
        !output.challenges || !output.witness_evaluation || !output.output_claim ||
        !output.transcript || !output.success) return cudaErrorInvalidValue;

    auto* plan = new (std::nothrow) Stage2Plan{};
    if (!plan) return cudaErrorMemoryAllocation;
    cudaError_t status = prepare(*plan, input);
    cudaStream_t capture_stream = nullptr;
    if (status == cudaSuccess) status = cudaStreamCreateWithFlags(&capture_stream, cudaStreamNonBlocking);
    if (status == cudaSuccess) status = capture(*plan, input, output, capture_stream);
    if (capture_stream) cudaStreamDestroy(capture_stream);
    if (status == cudaSuccess) *result = plan;
    else free_stage2(plan);
    return status;
}

cudaError_t launch_stage2(const Stage2Plan* plan, cudaStream_t stream) {
    return plan ? cudaGraphLaunch(plan->graph, stream) : cudaErrorInvalidValue;
}

}  // namespace akita_cuda
