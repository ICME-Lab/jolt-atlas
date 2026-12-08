#include "duplex.cuh"
#include "kernel_common.cuh"
#include "range_math.cuh"

#include <algorithm>
#include <new>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 256;
constexpr unsigned tail_bits = 9;
constexpr unsigned shards = 8;

struct RangeState {
    Ext claim, challenge;
    Duplex transcript;
    unsigned invalid;
};

struct Octet {
    Ext value, shifted, second;
};

template <unsigned Degree>
constexpr unsigned class_bits = Degree == 2 ? 1 : 2;

template <unsigned Degree>
constexpr unsigned class_count = 1u << (8 * class_bits<Degree>);

template <unsigned Degree>
constexpr unsigned quad_count = 1u << (4 * class_bits<Degree>);

__device__ void atomic_field_add(uint64_t* target, uint64_t addend) {
    auto* address = reinterpret_cast<unsigned long long*>(target);
    uint64_t previous = atomicCAS(address, 0ull, 0ull);
    for (;;) {
        const uint64_t old = atomicCAS(address, previous, add(previous, addend));
        if (old == previous) return;
        previous = old;
    }
}

__device__ void atomic_ext_add(Ext* target, Ext value) {
    if (value.c0) atomic_field_add(&target->c0, value.c0);
    if (value.c1) atomic_field_add(&target->c1, value.c1);
}

// Each partial column sum fits in 32 bits: at most 32 packed 24-bit
// pieces contribute. Recombine them with the same wide reduction as Fp64.
__device__ uint64_t warp_field_sum(unsigned group, uint64_t value) {
    const uint64_t low = __reduce_add_sync(group, unsigned(value & 0xffffffu));
    const uint64_t mid = __reduce_add_sync(group, unsigned(value >> 24 & 0xffffffu));
    const uint64_t high = __reduce_add_sync(group, unsigned(value >> 48));
    const uint64_t prefix = low + (mid << 24);
    const uint64_t total = prefix + (high << 48);
    return reduce({total, (high >> 16) + (total < prefix)});
}

__device__ void add_class(unsigned active, unsigned code, Ext* histogram, Ext weight) {
    const unsigned group = __match_any_sync(active, code);
    if (!code) return;
    if (__popc(group) > 1) {
        weight = {warp_field_sum(group, weight.c0), warp_field_sum(group, weight.c1)};
    }
    if ((threadIdx.x % 32) == unsigned(__ffs(group) - 1)) atomic_ext_add(histogram, weight);
}

template <unsigned Degree>
__device__ unsigned digit_class(Stage1Input input, size_t index, RangeState* state) {
    const int digit = read_digit(input, index);
    const unsigned result = digit < 0 ? unsigned(-digit - 1) : unsigned(digit);
    if (result >= Degree) {
        atomicOr(&state->invalid, 1u);
        return 0;
    }
    return result;
}

template <unsigned Degree>
__device__ unsigned octet_class(Stage1Input input, size_t start, RangeState* state) {
    unsigned code = 0;
    if (start + 8 <= input.live_digits) {
        // Every octet starts on a byte boundary. Load its packed bytes once.
        const unsigned width = input.digit_bits;
        const uint8_t* bytes = input.digits + start / 8 * width;
        uint64_t word = 0;
        for (unsigned i = 0; i < width; ++i) word |= uint64_t(bytes[i]) << (8 * i);
        const unsigned mask = (1u << width) - 1;
        const unsigned sign = 1u << (width - 1);
        unsigned invalid = 0;
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned raw = unsigned(word >> (i * width)) & mask;
            const int digit = int(raw ^ sign) - int(sign);
            const unsigned value = digit < 0 ? unsigned(-digit - 1) : unsigned(digit);
            invalid |= value >= Degree;
            code |= (value & (Degree - 1)) << (i * class_bits<Degree>);
        }
        if (invalid) atomicOr(&state->invalid, 1u);
    } else {
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            code |= digit_class<Degree>(input, start + i, state) << (i * class_bits<Degree>);
        }
    }
    return code;
}

template <unsigned Degree>
__device__ Ext image_at(unsigned code, unsigned index) {
    return range_image(code >> (class_bits<Degree> * index) & (Degree - 1));
}

template <unsigned Degree>
__device__ RangeRound block_sum(RangeRound in, Ext* shared) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned warp = threadIdx.x / 32;
    #pragma unroll
    for (unsigned c = 0; c < Degree; ++c) {
        Ext sum = in.terms[c];
        for (unsigned step = 16; step; step /= 2) sum = sum + shuffle_down(sum, step);
        if (lane == 0) shared[c * (threads / 32) + warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (unsigned c = 0; c < Degree; ++c) {
            Ext sum = lane < threads / 32 ? shared[c * (threads / 32) + lane] : Ext{};
            for (unsigned step = 16; step; step /= 2) sum = sum + shuffle_down(sum, step);
            in.terms[c] = sum;
        }
    }
    return in;
}

template <unsigned Degree>
__device__ void emit(RangeRound message, Ext tau, unsigned round,
                     RangeState* state, Stage1Output output) {
    const unsigned lane = threadIdx.x;
    uint64_t my_word = 0;
    #pragma unroll
    for (unsigned c = 0; c < Degree; ++c) {
        const uint64_t lo = lane_word(message.terms[c].c0, 0);
        const uint64_t hi = lane_word(message.terms[c].c1, 0);
        if (lane == 2 * c) my_word = lo;
        if (lane == 2 * c + 1) my_word = hi;
    }
    DuplexWarp transcript(state->transcript);
    transcript.absorb_words(my_word, 2 * Degree);
    Ext r{};
    const bool valid = transcript.challenge(r);
    transcript.store(state->transcript);
    if (lane == 0) {
        Ext eval{}, at_one{};
        for (unsigned c = Degree; c > 0; --c) {
            eval = (eval + message.terms[c - 1]) * r;
            at_one = at_one + message.terms[c - 1];
        }
        state->claim = state->claim - tau * at_one + eval;
        state->challenge = r;
        if (!valid) state->invalid = 1;
        output.messages[round] = message;
        output.challenges[round] = r;
    }
}

__global__ void init_range(Stage1Input input, Stage1Output output, RangeState* state) {
    DuplexWarp transcript(*input.transcript);
    transcript.absorb_words(0, 2);
    transcript.store(state->transcript);
    if (threadIdx.x == 0) {
        state->claim = {};
        state->invalid = 0;
        *output.success = 0;
    }
}

__global__ void eq_factors(const Ext* point, Ext* low, Ext* high,
                           unsigned low_bits, unsigned high_bits) {
    const size_t i = size_t(blockIdx.x) * threads + threadIdx.x;
    if (i < (size_t{1} << low_bits)) low[i] = eq_table(point, low_bits, i);
    if (i < (size_t{1} << high_bits)) high[i] = eq_table(point + low_bits, high_bits, i);
}

template <unsigned Degree>
__global__ void class_histogram(Stage1Input input, RangeState* state, const Ext* low, const Ext* high,
                                Ext* hist, size_t pairs) {
    const size_t i = size_t(blockIdx.x) * threads + threadIdx.x;
    const unsigned active = __ballot_sync(0xffffffffu, i < pairs);
    if (i >= pairs) return;
    const unsigned even = octet_class<Degree>(input, 16 * i, state);
    const unsigned odd = octet_class<Degree>(input, 16 * i + 8, state);
    const Ext weight = low[threadIdx.x] * high[blockIdx.x];
    Ext* row = hist + (blockIdx.x % shards) * (2 * class_count<Degree>);
    add_class(active, even, &row[2 * even], weight);
    add_class(active, odd, &row[2 * odd + 1], weight);
}

template <unsigned Degree>
__global__ void merge_histogram(const Ext* hist, Ext* pair_weights, Ext* quad_weights,
                                 const Ext* tau) {
    const unsigned code = blockIdx.x * threads + threadIdx.x;
    Ext even{}, odd{};
    for (unsigned shard = 0; shard < shards; ++shard) {
        const Ext* weights = hist + shard * (2 * class_count<Degree>);
        even = even + weights[2 * code];
        odd = odd + weights[2 * code + 1];
    }
    pair_weights[2 * code] = even;
    pair_weights[2 * code + 1] = odd;
    if (!code) return;
    const Ext octet_weight = fold(even, odd, tau[3]);
    const unsigned mask = quad_count<Degree> - 1;
    const unsigned lo = code & mask;
    const unsigned hi = code / quad_count<Degree>;
    if (lo) atomic_ext_add(&quad_weights[lo], octet_weight * (Ext{1, 0} - tau[2]));
    if (hi) atomic_ext_add(&quad_weights[hi], octet_weight * tau[2]);
}

template <unsigned Degree>
__global__ void quad_round(unsigned round, const Ext* weights, const Ext* tau, const RangeState* state,
                            RangeRound* sums) {
    const unsigned code = threadIdx.x;
    RangeRound local{}, other{};
    if (code < quad_count<Degree>) {
        const Ext weight = weights[code];
        const Ext a = image_at<Degree>(code, 0), b = image_at<Degree>(code, 1);
        const Ext c = image_at<Degree>(code, 2), d = image_at<Degree>(code, 3);
        if (round == 0) {
            range_terms<Degree>(local.terms, a, b, weight * (Ext{1, 0} - tau[1]));
            range_terms<Degree>(other.terms, c, d, weight * tau[1]);
            for (unsigned i = 0; i < Degree; ++i) local.terms[i] = local.terms[i] + other.terms[i];
        } else {
            const Ext r = state->challenge;
            range_terms<Degree>(local.terms, fold(a, b, r), fold(c, d, r), weight);
        }
    }
    __shared__ Ext shared[Degree * (threads / 32)];
    const RangeRound sum = block_sum<Degree>(local, shared);
    if (code == 0) sums[0] = sum;
}

template <unsigned Degree>
__global__ void make_quad_values(const Ext* challenges, Ext* quads) {
    const unsigned code = threadIdx.x;
    if (code >= quad_count<Degree>) return;
    const Ext lo = fold(image_at<Degree>(code, 0), image_at<Degree>(code, 1), challenges[0]);
    const Ext hi = fold(image_at<Degree>(code, 2), image_at<Degree>(code, 3), challenges[0]);
    quads[code] = fold(lo, hi, challenges[1]);
}

template <unsigned Degree>
__global__ void octet_round(const Ext* pair_weights, const Ext* quads, const Ext* tau,
                            RangeRound* sums) {
    const unsigned code = blockIdx.x * threads + threadIdx.x;
    const Ext lo = quads[code & (quad_count<Degree> - 1)];
    const Ext hi = quads[code / quad_count<Degree>];
    RangeRound local{};
    range_terms<Degree>(local.terms, lo, hi, fold(pair_weights[2 * code], pair_weights[2 * code + 1], tau[3]));
    __shared__ Ext shared[Degree * (threads / 32)];
    const RangeRound sum = block_sum<Degree>(local, shared);
    if (threadIdx.x == 0) sums[blockIdx.x] = sum;
}

template <unsigned Degree>
__global__ void make_octet_values(const Ext* quads, const Ext* challenges, Octet* octets) {
    const unsigned code = blockIdx.x * threads + threadIdx.x;
    const Ext value = fold(quads[code & (quad_count<Degree> - 1)], quads[code / quad_count<Degree>],
                           challenges[2]);
    const Ext shifted = value - Ext{5, 0};
    octets[code] = {value, shifted, Degree == 4 ? square(shifted) - Ext{7, 0} : Ext{}};
}

template <unsigned Degree>
__global__ void octet_pair_round(Stage1Input input, RangeState* state, const Octet* octets,
                                 const Ext* low, const Ext* high, size_t pairs, RangeRound* sums) {
    const size_t i = size_t(blockIdx.x) * threads + threadIdx.x;
    RangeRound local{};
    if (i < pairs) {
        const Octet left = octets[octet_class<Degree>(input, 16 * i, state)];
        const Octet right = octets[octet_class<Degree>(input, 16 * i + 8, state)];
        const Ext delta = right.value - left.value;
        const Ext delta_squared = square(delta);
        const Ext weighted = low[threadIdx.x] * delta_squared;
        if constexpr (Degree == 2) {
            local.terms[1] = weighted;
        } else {
            local.terms[1] = times_six(left.second * weighted);
            local.terms[2] = times_four(left.shifted * (weighted * delta));
            local.terms[3] = weighted * delta_squared;
        }
    }
    __shared__ Ext shared[Degree * (threads / 32)];
    RangeRound sum = block_sum<Degree>(local, shared);
    if (threadIdx.x == 0) {
        for (unsigned c = 1; c < Degree; ++c) sum.terms[c] = sum.terms[c] * high[blockIdx.x];
        sums[blockIdx.x] = sum;
    }
}

// Recover the linear coefficient from Q(right)-Q(left), using the same
// per-class weights as the first three rounds.
template <unsigned Degree>
__global__ void octet_difference(const Octet* octets, const Ext* weights, RangeRound* sums) {
    const unsigned code = blockIdx.x * threads + threadIdx.x;
    RangeRound local{};
    local.terms[0] = range_polynomial<Degree>(octets[code].value) *
                     (weights[2 * code + 1] - weights[2 * code]);
    __shared__ Ext shared[Degree * (threads / 32)];
    const RangeRound sum = block_sum<Degree>(local, shared);
    if (threadIdx.x == 0) sums[blockIdx.x] = sum;
}

template <unsigned Degree>
__device__ Ext folded_octets(Stage1Input input, RangeState* state, const Octet* octets, size_t i) {
    const Ext left = octets[octet_class<Degree>(input, 16 * i, state)].value;
    const Ext right = octets[octet_class<Degree>(input, 16 * i + 8, state)].value;
    return fold(left, right, state->challenge);
}

template <unsigned Degree, unsigned Mode>
__device__ Ext suffix_value(Stage1Input input, RangeState* state, const Octet* octets,
                            const Ext* old, size_t i) {
    if constexpr (Mode == 0) return range_image(digit_class<Degree>(input, i, state));
    if constexpr (Mode == 1) return folded_octets<Degree>(input, state, octets, i);
    return fold(old[2 * i], old[2 * i + 1], state->challenge);
}

template <unsigned Degree, unsigned Mode>
__global__ void suffix_round(Stage1Input input, RangeState* state, const Octet* octets,
                              const Ext* old, Ext* next, const Ext* low, const Ext* high,
                              RangeRound* sums) {
    const size_t pos = (size_t(blockIdx.x) * threads + threadIdx.x) * 2;
    const Ext left = suffix_value<Degree, Mode>(input, state, octets, old, pos);
    const Ext right = suffix_value<Degree, Mode>(input, state, octets, old, pos + 1);
    next[pos] = left;
    next[pos + 1] = right;
    RangeRound local{};
    range_terms<Degree>(local.terms, left, right, low[threadIdx.x]);
    __shared__ Ext shared[Degree * (threads / 32)];
    RangeRound sum = block_sum<Degree>(local, shared);
    if (threadIdx.x == 0) {
        for (unsigned c = 0; c < Degree; ++c) sum.terms[c] = sum.terms[c] * high[blockIdx.x];
        sums[blockIdx.x] = sum;
    }
}

template <unsigned Degree>
__global__ void reduce(const RangeRound* input, unsigned count, RangeRound* output) {
    const unsigned i = blockIdx.x * threads + threadIdx.x;
    __shared__ Ext shared[Degree * (threads / 32)];
    const RangeRound sum = block_sum<Degree>(i < count ? input[i] : RangeRound{}, shared);
    if (threadIdx.x == 0) output[blockIdx.x] = sum;
}

template <unsigned Degree>
__global__ void finish(const RangeRound* input, unsigned count, const Ext* tau, unsigned round,
                        bool difference, RangeState* state, Stage1Output output) {
    const unsigned i = threadIdx.x;
    __shared__ Ext shared[Degree * (threads / 32)];
    RangeRound sum = block_sum<Degree>(i < count ? input[i] : RangeRound{}, shared);
    if (i == 0 && difference) {
        for (unsigned c = 1; c < Degree; ++c) sum.terms[0] = sum.terms[0] - sum.terms[c];
    }
    if (i < 32) emit<Degree>(sum, tau[round], round, state, output);
}

template <unsigned Degree, unsigned Mode>
__global__ void range_tail(Stage1Input input, Stage1Output output, RangeState* state, unsigned start,
                            const Octet* octets, const Ext* source) {
    __shared__ Ext values[1 << tail_bits];
    __shared__ Ext shared[Degree * (threads / 32)];
    const unsigned i = threadIdx.x;
    unsigned size = 1u << (input.variables - start);
    for (unsigned j = i; j < size; j += threads) {
        values[j] = suffix_value<Degree, Mode>(input, state, octets, source, j);
    }
    __syncthreads();
    for (unsigned r = start; r < input.variables; ++r, size /= 2) {
        RangeRound local{};
        if (i < size / 2) {
            const Ext eq = eq_table(input.equality_point + r + 1, input.variables - r - 1, i);
            range_terms<Degree>(local.terms, values[2 * i], values[2 * i + 1], eq);
        }
        const RangeRound sum = block_sum<Degree>(local, shared);
        if (i < 32) emit<Degree>(sum, input.equality_point[r], r, state, output);
        __syncthreads();
        Ext next{};
        if (i < size / 2) next = fold(values[2 * i], values[2 * i + 1], state->challenge);
        __syncthreads();
        if (i < size / 2) values[i] = next;
        __syncthreads();
    }

    if (i < 32) {
        DuplexWarp transcript(state->transcript);
        transcript.store(*output.transcript);
    }
    if (i == 0) {
        const Ext image = values[0];
        const Ext expected = range_polynomial<Degree>(image);
        *output.range_image_evaluation = image;
        *output.output_claim = state->claim;
        *output.success = state->invalid == 0 && expected.c0 == state->claim.c0
                         && expected.c1 == state->claim.c1;
    }
}

}  // namespace

struct Stage1Plan {
    cudaGraphExec_t graph{};
    RangeState* state{};
    Ext* low{};
    Ext* high{};
    Ext* histogram{};
    Ext* pair_weights{};
    Ext* quad_weights{};
    Ext* quads{};
    Octet* octets{};
    Ext* values[2]{};
    RangeRound* sums[2]{};
};

void free_stage1(Stage1Plan* plan) {
    if (!plan) return;
    if (plan->graph) cudaGraphExecDestroy(plan->graph);
    void* buffers[] = {plan->state, plan->low, plan->high, plan->histogram, plan->pair_weights,
                       plan->quad_weights, plan->quads, plan->octets, plan->values[0], plan->values[1],
                       plan->sums[0], plan->sums[1]};
    for (auto* p : buffers) if (p) cudaFree(p);
    delete plan;
}

namespace {

template <typename T>
cudaError_t allocate(T*& pointer, size_t count) {
    return count ? cudaMalloc(reinterpret_cast<void**>(&pointer), count * sizeof(T)) : cudaSuccess;
}

unsigned blocks_for(size_t count) {
    return unsigned((count + threads - 1) / threads);
}

bool use_prefix(Stage1Input input) {
    return input.variables >= 4 && input.live_digits >= (input.basis == 4 ? 2048 : 262144);
}

template <unsigned Degree>
cudaError_t prepare(Stage1Plan& p, Stage1Input input, bool prefix) {
    const size_t domain = size_t{1} << input.variables;
    const size_t suffix = prefix ? domain / 16 : domain;
    const unsigned large = suffix > (1 << tail_bits) ? blocks_for(suffix / 2) : 0;
    const unsigned pairs = prefix ? blocks_for((input.live_digits + 15) / 16) : 0;
    const unsigned classes = prefix ? class_count<Degree> : 0;
    const unsigned quads = prefix ? quad_count<Degree> : 0;
    const unsigned sum_count = std::max(large, pairs + blocks_for(classes));
    cudaError_t status;
    if ((status = allocate(p.state, 1)) != cudaSuccess ||
        (status = allocate(p.low, sum_count ? threads : 0)) != cudaSuccess ||
        (status = allocate(p.high, std::max(large, prefix ? blocks_for(domain / 16) : 0u))) != cudaSuccess ||
        (status = allocate(p.histogram, 2 * shards * classes)) != cudaSuccess ||
        (status = allocate(p.pair_weights, 2 * classes)) != cudaSuccess ||
        (status = allocate(p.quad_weights, quads)) != cudaSuccess ||
        (status = allocate(p.quads, quads)) != cudaSuccess ||
        (status = allocate(p.octets, classes)) != cudaSuccess ||
        (status = allocate(p.values[0], large ? suffix : 0)) != cudaSuccess ||
        (status = allocate(p.values[1], large > 2 ? suffix / 2 : 0)) != cudaSuccess ||
        (status = allocate(p.sums[0], sum_count)) != cudaSuccess ||
        (status = allocate(p.sums[1], sum_count > threads ? blocks_for(sum_count) : 0)) != cudaSuccess) {
        return status;
    }
    return cudaSuccess;
}

template <unsigned Degree>
void finish_sums(Stage1Plan& plan, Stage1Input input, Stage1Output output,
                 unsigned count, unsigned round, cudaStream_t stream, bool difference = false) {
    unsigned slot = 0;
    while (count > threads) {
        const unsigned next = blocks_for(count);
        reduce<Degree><<<next, threads, 0, stream>>>(plan.sums[slot], count, plan.sums[1 - slot]);
        count = next;
        slot = 1 - slot;
    }
    finish<Degree><<<1, threads, 0, stream>>>(plan.sums[slot], count, input.equality_point,
                                             round, difference, plan.state, output);
}

void fill_eq(Stage1Plan& plan, const Ext* tau, unsigned bits, cudaStream_t stream) {
    const unsigned low_bits = std::min(bits, 8u);
    const unsigned high_bits = bits - low_bits;
    eq_factors<<<blocks_for(size_t{1} << std::max(low_bits, high_bits)), threads, 0, stream>>>(
        tau, plan.low, plan.high, low_bits, high_bits);
}

template <unsigned Degree>
cudaError_t capture(Stage1Plan& plan, Stage1Input input, Stage1Output output, bool prefix,
                    cudaStream_t stream) {
    cudaError_t status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (status != cudaSuccess) return status;
    init_range<<<1, 32, 0, stream>>>(input, output, plan.state);
    if (prefix) {
        const unsigned classes_grid = blocks_for(class_count<Degree>);
        const size_t pairs = (input.live_digits + 15) / 16;
        const unsigned grid = blocks_for(pairs);
        const Ext* tau = input.equality_point;
        status = cudaMemsetAsync(plan.histogram, 0, 2 * shards * class_count<Degree> * sizeof(Ext), stream);
        if (status == cudaSuccess) status = cudaMemsetAsync(plan.quad_weights, 0, quad_count<Degree> * sizeof(Ext), stream);
        if (status == cudaSuccess) {
            fill_eq(plan, tau + 4, input.variables - 4, stream);
            class_histogram<Degree><<<grid, threads, 0, stream>>>(input, plan.state, plan.low, plan.high,
                                                                   plan.histogram, pairs);
            merge_histogram<Degree><<<classes_grid, threads, 0, stream>>>(plan.histogram, plan.pair_weights,
                                                                            plan.quad_weights, tau);
            for (unsigned round = 0; round < 2; ++round) {
                quad_round<Degree><<<1, threads, 0, stream>>>(round, plan.quad_weights, tau, plan.state, plan.sums[0]);
                finish_sums<Degree>(plan, input, output, 1, round, stream);
            }
            make_quad_values<Degree><<<1, threads, 0, stream>>>(output.challenges, plan.quads);
            octet_round<Degree><<<classes_grid, threads, 0, stream>>>(plan.pair_weights, plan.quads, tau, plan.sums[0]);
            finish_sums<Degree>(plan, input, output, classes_grid, 2, stream);
            make_octet_values<Degree><<<classes_grid, threads, 0, stream>>>(plan.quads, output.challenges, plan.octets);
            octet_pair_round<Degree><<<grid, threads, 0, stream>>>(input, plan.state, plan.octets, plan.low,
                                                                   plan.high, pairs, plan.sums[0]);
            octet_difference<Degree><<<classes_grid, threads, 0, stream>>>(plan.octets, plan.pair_weights,
                                                                            plan.sums[0] + grid);
            finish_sums<Degree>(plan, input, output, grid + classes_grid, 3, stream, true);
        }
    }

    if (status == cudaSuccess) {
        const unsigned start = prefix ? 4 : 0;
        unsigned round = start;
        const Ext* old = nullptr;
        for (; input.variables - round > tail_bits; ++round) {
            const unsigned blocks = 1u << (input.variables - round - 9);
            Ext* next = plan.values[(round - start) % 2];
            fill_eq(plan, input.equality_point + round + 1, input.variables - round - 1, stream);
            if (round > start) {
                suffix_round<Degree, 2><<<blocks, threads, 0, stream>>>(input, plan.state, nullptr, old, next,
                                                                        plan.low, plan.high, plan.sums[0]);
            } else if (prefix) {
                suffix_round<Degree, 1><<<blocks, threads, 0, stream>>>(input, plan.state, plan.octets, nullptr, next,
                                                                        plan.low, plan.high, plan.sums[0]);
            } else {
                suffix_round<Degree, 0><<<blocks, threads, 0, stream>>>(input, plan.state, nullptr, nullptr, next,
                                                                        plan.low, plan.high, plan.sums[0]);
            }
            finish_sums<Degree>(plan, input, output, blocks, round, stream);
            old = next;
        }
        if (round > start) range_tail<Degree, 2><<<1, threads, 0, stream>>>(input, output, plan.state, round, nullptr, old);
        else if (prefix) range_tail<Degree, 1><<<1, threads, 0, stream>>>(input, output, plan.state, round, plan.octets, nullptr);
        else range_tail<Degree, 0><<<1, threads, 0, stream>>>(input, output, plan.state, round, nullptr, nullptr);
    }

    const cudaError_t launch = cudaGetLastError();
    cudaGraph_t graph = nullptr;
    const cudaError_t end = cudaStreamEndCapture(stream, &graph);
    if (status == cudaSuccess) status = launch == cudaSuccess ? end : launch;
    if (status == cudaSuccess) status = cudaGraphInstantiate(&plan.graph, graph, 0);
    if (graph) cudaGraphDestroy(graph);
    return status;
}

}  // namespace

cudaError_t build_stage1(Stage1Plan** result, Stage1Input input, Stage1Output output) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    if ((input.basis != 4 && input.basis != 8) || input.variables == 0 || input.variables > 32 ||
        input.digit_bits == 0 || input.digit_bits > 8 ||
        input.live_digits > (size_t{1} << input.variables) || (input.live_digits && !input.digits) ||
        !input.equality_point || !input.transcript || !output.messages || !output.challenges ||
        !output.range_image_evaluation || !output.output_claim || !output.transcript ||
        !output.success) return cudaErrorInvalidValue;

    auto* plan = new (std::nothrow) Stage1Plan{};
    if (!plan) return cudaErrorMemoryAllocation;
    const bool prefix = use_prefix(input);
    cudaError_t status = input.basis == 4 ? prepare<2>(*plan, input, prefix) : prepare<4>(*plan, input, prefix);
    cudaStream_t stream = nullptr;
    if (status == cudaSuccess) status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (status == cudaSuccess) {
        status = input.basis == 4 ? capture<2>(*plan, input, output, prefix, stream)
                                 : capture<4>(*plan, input, output, prefix, stream);
    }
    if (stream) cudaStreamDestroy(stream);
    if (status == cudaSuccess) *result = plan;
    else free_stage1(plan);
    return status;
}

cudaError_t launch_stage1(const Stage1Plan* plan, cudaStream_t stream) {
    return plan ? cudaGraphLaunch(plan->graph, stream) : cudaErrorInvalidValue;
}

}  // namespace akita_cuda
