#include "duplex.cuh"
#include "workspace.cuh"
#include "kernel_common.cuh"
#include "opening_kernels.cuh"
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
    Ext range_claim, eq_prefix;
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

struct alignas(16) IntegerBin {
    unsigned long long low0, high0, low1, high1;
};

// Even at 2^32 input digits, a bin receives at most 2^29 octets.
// Each integer counter therefore needs at most 61 bits.
__device__ void add_weight(IntegerBin* bin, Ext weight) {
    atomicAdd(&bin->low0, static_cast<unsigned long long>(uint32_t(weight.c0)));
    atomicAdd(&bin->high0, static_cast<unsigned long long>(weight.c0 >> 32));
    atomicAdd(&bin->low1, static_cast<unsigned long long>(uint32_t(weight.c1)));
    atomicAdd(&bin->high1, static_cast<unsigned long long>(weight.c1 >> 32));
}

__device__ void add_weight(Ext* bin, Ext weight) { atomic_ext_add(bin, weight); }

__device__ uint64_t reduce_limbs(uint64_t low, uint64_t high) {
    const uint64_t joined = low + (high << 32);
    return reduce({joined, (high >> 32) + (joined < low)});
}

__device__ Ext bin_value(IntegerBin bin) {
    return {reduce_limbs(bin.low0, bin.high0), reduce_limbs(bin.low1, bin.high1)};
}

__device__ Ext bin_value(Ext bin) { return bin; }

__device__ IntegerBin operator+(IntegerBin a, IntegerBin b) {
    return {a.low0 + b.low0, a.high0 + b.high0, a.low1 + b.low1, a.high1 + b.high1};
}

template <typename Bin>
__device__ void add_class(unsigned active, unsigned code, Bin* histogram, Ext weight) {
    const unsigned group = __match_any_sync(active, code);
    if (!code) return;
    if (__popc(group) > 1) {
        weight = {warp_field_sum(group, weight.c0), warp_field_sum(group, weight.c1)};
    }
    if ((threadIdx.x % 32) == unsigned(__ffs(group) - 1)) add_weight(histogram, weight);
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
        const uint8_t* bytes = digit_bytes(input) + start / 8 * width;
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

template <unsigned Degree, size_t Capacity>
__device__ RangeRound block_sum(RangeRound in, Ext (&shared)[Capacity]) {
    static_assert(Capacity >= Degree * (threads / 32), "insufficient shared storage for block reduction");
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

template <unsigned Degree, typename Output>
__device__ void emit(RangeRound message, Ext tau, unsigned round,
                     RangeState* state, Output output) {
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

template <unsigned Degree, typename Bin>
__global__ void class_histogram(Stage1Input input, RangeState* state, const Ext* low, const Ext* high,
                                Bin* hist, size_t pairs) {
    const size_t i = size_t(blockIdx.x) * threads + threadIdx.x;
    const unsigned active = __ballot_sync(0xffffffffu, i < pairs);
    if (i >= pairs) return;
    const unsigned even = octet_class<Degree>(input, 16 * i, state);
    const unsigned odd = octet_class<Degree>(input, 16 * i + 8, state);
    const Ext weight = low[threadIdx.x] * high[blockIdx.x];
    Bin* row = hist + (blockIdx.x % shards) * (2 * class_count<Degree>);
    add_class(active, even, &row[2 * even], weight);
    add_class(active, odd, &row[2 * odd + 1], weight);
}

template <unsigned Degree, typename Bin>
__global__ void merge_histogram(const Bin* hist, Ext* pair_weights, Ext* quad_weights,
                                 const Ext* tau) {
    const unsigned code = blockIdx.x * threads + threadIdx.x;
    Bin even_sum{}, odd_sum{};
    for (unsigned shard = 0; shard < shards; ++shard) {
        const Bin* weights = hist + shard * (2 * class_count<Degree>);
        even_sum = even_sum + weights[2 * code];
        odd_sum = odd_sum + weights[2 * code + 1];
    }
    const Ext even = bin_value(even_sum), odd = bin_value(odd_sum);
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
    void* histogram{};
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
    for (auto* p : buffers) if (p) scratch_release(p);
    delete plan;
}

namespace {

template <typename T>
cudaError_t allocate(T*& pointer, size_t count) {
    return count ? scratch_allocate(reinterpret_cast<void**>(&pointer), count * sizeof(T)) : cudaSuccess;
}

unsigned blocks_for(size_t count) {
    return unsigned((count + threads - 1) / threads);
}

bool use_prefix(Stage1Input input) {
    return input.variables >= 4 && input.live_digits >= (input.basis == 4 ? 2048 : 262144);
}

template <unsigned Degree>
cudaError_t prepare(Stage1Plan& p, Stage1Input input, bool prefix, size_t bin_bytes) {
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
        (status = classes ? scratch_allocate(&p.histogram, 2 * shards * classes * bin_bytes) : cudaSuccess) != cudaSuccess ||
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

template <unsigned Degree, typename Bin>
cudaError_t record_range(Stage1Plan& plan, Stage1Input input, Stage1Output output, bool prefix,
                         cudaStream_t stream, const RangeBenchmark* bench) {
    cudaError_t status = cudaSuccess;
    init_range<<<1, 32, 0, stream>>>(input, output, plan.state);
    if (prefix) {
        const unsigned classes_grid = blocks_for(class_count<Degree>);
        const size_t pairs = (input.live_digits + 15) / 16;
        const unsigned grid = blocks_for(pairs);
        const Ext* tau = input.equality_point;
        status = cudaMemsetAsync(plan.histogram, 0, 2 * shards * class_count<Degree> * sizeof(Bin), stream);
        if (status == cudaSuccess) status = cudaMemsetAsync(plan.quad_weights, 0, quad_count<Degree> * sizeof(Ext), stream);
        if (status == cudaSuccess) {
            fill_eq(plan, tau + 4, input.variables - 4, stream);
            auto* histogram = static_cast<Bin*>(plan.histogram);
            if (bench) {
                status = cudaEventRecordWithFlags(bench->histogram_start, stream, cudaEventRecordExternal);
                if (status != cudaSuccess) return status;
            }
            class_histogram<Degree><<<grid, threads, 0, stream>>>(input, plan.state, plan.low, plan.high,
                                                                   histogram, pairs);
            if (bench) {
                status = cudaEventRecordWithFlags(bench->histogram_done, stream, cudaEventRecordExternal);
                if (status != cudaSuccess) return status;
            }
            merge_histogram<Degree><<<classes_grid, threads, 0, stream>>>(histogram, plan.pair_weights,
                                                                           plan.quad_weights, tau);
            if (bench) {
                status = cudaEventRecordWithFlags(bench->merge_done, stream, cudaEventRecordExternal);
                if (status != cudaSuccess) return status;
            }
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

    const auto launch = cudaGetLastError();
    return status == cudaSuccess ? launch : status;
}

}  // namespace

static cudaError_t prepare_range(Stage1Plan** result, Stage1Input input, size_t bin_bytes) {
    auto* plan = new (std::nothrow) Stage1Plan{};
    if (!plan) return cudaErrorMemoryAllocation;
    const bool prefix = use_prefix(input);
    const auto status = input.basis == 4 ? prepare<2>(*plan, input, prefix, bin_bytes)
                                         : prepare<4>(*plan, input, prefix, bin_bytes);
    if (status == cudaSuccess) *result = plan;
    else free_stage1(plan);
    return status;
}

cudaError_t prepare_stage1_range(Stage1Plan** result, Stage1Input input) {
    return prepare_range(result, input, sizeof(Ext));
}

template <typename Bin>
static cudaError_t record_range_by_basis(Stage1Plan* plan, Stage1Input input, Stage1Output output,
                                        cudaStream_t stream, const RangeBenchmark* bench) {
    const bool prefix = use_prefix(input);
    return input.basis == 4 ? record_range<2, Bin>(*plan, input, output, prefix, stream, bench)
                            : record_range<4, Bin>(*plan, input, output, prefix, stream, bench);
}

cudaError_t record_stage1_range(Stage1Plan* plan, Stage1Input input,
                               Stage1Output output, cudaStream_t stream) {
    return record_range_by_basis<Ext>(plan, input, output, stream, nullptr);
}

cudaError_t build_stage1(Stage1Plan** result, Stage1Input input, Stage1Output output,
                         const RangeBenchmark* bench) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    if ((input.basis != 4 && input.basis != 8) || input.variables == 0 || input.variables > 32 ||
        input.digit_bits == 0 || input.digit_bits > 8 ||
        input.live_digits > (size_t{1} << input.variables) || (input.live_digits && !input.digits) ||
        !input.equality_point || !input.transcript || !output.messages || !output.challenges ||
        !output.range_image_evaluation || !output.output_claim || !output.transcript ||
        !output.success) return cudaErrorInvalidValue;

    Stage1Plan* plan = nullptr;
    const bool integer_bins = bench && bench->integer_bins;
    auto status = prepare_range(&plan, input, integer_bins ? sizeof(IntegerBin) : sizeof(Ext));
    cudaStream_t stream = nullptr;
    if (status == cudaSuccess) status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (status == cudaSuccess) status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (status == cudaSuccess) {
        status = integer_bins ? record_range_by_basis<IntegerBin>(plan, input, output, stream, bench)
                              : record_range_by_basis<Ext>(plan, input, output, stream, bench);
        cudaGraph_t graph = nullptr;
        const auto end = cudaStreamEndCapture(stream, &graph);
        if (status == cudaSuccess) status = end;
        if (status == cudaSuccess) status = cudaGraphInstantiate(&plan->graph, graph, 0);
        if (graph) cudaGraphDestroy(graph);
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

namespace akita_cuda {
namespace {

constexpr unsigned tree_tail_bits = 8;
constexpr size_t tree_tail_size = 1u << tree_tail_bits;

template <unsigned Lanes>
struct Node {
    Ext values[Lanes];
};

template <unsigned Lanes>
__device__ Node<Lanes> class_node(Stage1TreeInput input, unsigned id) {
    Node<Lanes> row{};
    if constexpr (Lanes == 1) {
        row.values[0] = range_image(id);
    } else {
        for (unsigned lane = 0; lane < Lanes; ++lane) {
            row.values[lane] = input.class_nodes[id * Lanes + lane];
        }
    }
    return row;
}

template <unsigned Lanes>
__device__ Node<Lanes> fold_node(Node<Lanes> left, Node<Lanes> right, Ext challenge) {
    #pragma unroll
    for (unsigned lane = 0; lane < Lanes; ++lane) {
        left.values[lane] = fold(left.values[lane], right.values[lane], challenge);
    }
    return left;
}

template <unsigned Degree, unsigned Lanes>
__device__ RangeRound tree_terms(Stage1TreeInput input, Node<Lanes> left, Node<Lanes> right) {
    RangeRound out{};
    if constexpr (Lanes == 1) {
        const Ext a = left.values[0], b = right.values[0];
        const auto evaluate = [&](Ext x) {
            Ext v = input.leaf_polynomial[Degree];
            for (int j = Degree - 1; j >= 0; --j) v = v * x + input.leaf_polynomial[j];
            return v;
        };
        const Ext q0 = evaluate(a);
        const Ext delta_sq = square(b - a);
        out.terms[0] = evaluate(b) - q0;
        if constexpr (Degree == 2) {
            out.terms[1] = input.leaf_polynomial[2] * delta_sq;
        } else {
            out.terms[1] = evaluate(a + a - b) - q0;
            out.terms[2] = evaluate(b + b - a) - q0;
            out.terms[3] = input.leaf_polynomial[4] * square(delta_sq);
        }
    } else {
        for (unsigned group = 0; group < Lanes / Degree; ++group) {
            const auto half = [&](unsigned i) {
                const Ext a = left.values[i] * left.values[i + 1];
                const Ext b = right.values[i] * right.values[i + 1];
                const Ext d = (right.values[i] - left.values[i]) * (right.values[i + 1] - left.values[i + 1]);
                return RangeRound{{a, b, d, {}}};
            };
            const auto head = half(group * Degree);
            RangeRound values{};
            if constexpr (Degree == 2) {
                values.terms[0] = head.terms[1] - head.terms[0];
                values.terms[1] = head.terms[2];
            } else {
                const auto tail = half(group * Degree + 2);
                const Ext q0 = head.terms[0] * tail.terms[0];
                const auto minus_one = [](RangeRound h) { return times_two(h.terms[0] + h.terms[2]) - h.terms[1]; };
                const auto two = [](RangeRound h) { return times_two(h.terms[1] + h.terms[2]) - h.terms[0]; };
                values.terms[0] = head.terms[1] * tail.terms[1] - q0;
                values.terms[1] = minus_one(head) * minus_one(tail) - q0;
                values.terms[2] = two(head) * two(tail) - q0;
                values.terms[3] = head.terms[2] * tail.terms[2];
            }
            for (unsigned j = 0; j < Degree; ++j) {
                out.terms[j] = out.terms[j] + input.parent_weights[group] * values.terms[j];
            }
        }
    }
    return out;
}

template <unsigned Degree>
__device__ RangeRound tree_coefficients(RangeRound values) {
    if constexpr (Degree == 2) {
        return {{values.terms[0] - values.terms[1], values.terms[1], {}, {}}};
    } else {
        constexpr Ext inverse_two{modulus / 2 + 1, 0};
        constexpr Ext inverse_six{modulus / 6 + 1, 0};
        const Ext even = (values.terms[0] + values.terms[1]) * inverse_two;
        const Ext odd = (values.terms[0] - values.terms[1]) * inverse_two;
        const Ext c4 = values.terms[3];
        const Ext c2 = even - c4;
        const Ext c3 = (values.terms[2] - times_two(odd) - times_four(c2) - times_four(times_four(c4))) * inverse_six;
        return {{odd - c3, c2, c3, c4}};
    }
}

template <unsigned Degree>
__global__ void finish_tree(const RangeRound* input, unsigned count, const Ext* point, unsigned round,
                             RangeState* state, Stage1TreeOutput output) {
    const unsigned i = threadIdx.x;
    __shared__ Ext shared[Degree * (threads / 32)];
    auto sum = block_sum<Degree>(i < count ? input[i] : RangeRound{}, shared);
    if (i == 0) sum = tree_coefficients<Degree>(sum);
    if (i < 32) emit<Degree>(sum, point[round], round, state, output);
}

__device__ unsigned tree_class_id(int digit, unsigned classes, RangeState* state) {
    const unsigned id = digit < 0 ? unsigned(-digit - 1) : unsigned(digit);
    if (id < classes) return id;
    atomicOr(&state->invalid, 1u);
    return 0;
}

__device__ unsigned tree_class(Stage1TreeInput input, size_t index, RangeState* state) {
    return tree_class_id(read_digit(input.witness, index), input.witness.basis / 2, state);
}

__device__ unsigned tree_pair(Stage1TreeInput input, size_t index, RangeState* state) {
    const PackedDigitPair digits = read_digit_pair(input.witness, 2 * index);
    const unsigned classes = input.witness.basis / 2;
    return tree_class_id(digits.left, classes, state) * classes +
           tree_class_id(digits.right, classes, state);
}

__global__ void init_tree(Stage1TreeInput input, Stage1TreeOutput output, RangeState* state) {
    const unsigned lane = threadIdx.x;
    const Ext claim = *input.claim;
    DuplexWarp transcript(*input.witness.transcript);
    transcript.absorb_words(lane == 0 ? claim.c0 : claim.c1, 2);
    transcript.store(state->transcript);
    if (lane == 0) {
        state->claim = claim;
        state->invalid = 0;
        if (input.norm_response) {
            state->range_claim = *input.norm_range_claim;
            state->eq_prefix = {1, 0};
        }
        *output.success = 0;
    }
}

__device__ RangeRound norm_terms(Ext left, Ext right) {
    const auto delta = right - left;
    return {{square(left), times_two(left * delta), square(delta), {}}};
}

__device__ Ext norm_value(const Ext* source, size_t index, size_t length) {
    return index < length ? source[index] : Ext{};
}

__device__ Ext norm_folded(const Ext* source, size_t index, size_t length, Ext challenge) {
    return fold(norm_value(source, 2 * index, length), norm_value(source, 2 * index + 1, length), challenge);
}

__global__ void collect_norm(const Ext* source, Ext* next, size_t live, size_t previous,
                             unsigned round, RangeState* state, RangeRound* sums) {
    const size_t i = 2 * (size_t(blockIdx.x) * threads + threadIdx.x);
    RangeRound local{};
    if (i < live) {
        const auto left = round ? norm_folded(source, i, previous, state->challenge) : source[i];
        const auto right = round ? norm_folded(source, i + 1, previous, state->challenge) : norm_value(source, i + 1, live);
        if (next) {
            next[i] = left;
            if (i + 1 < live) next[i + 1] = right;
        }
        local = norm_terms(left, right);
    }
    __shared__ Ext shared[3 * (threads / 32)];
    const auto sum = block_sum<3>(local, shared);
    if (threadIdx.x == 0) sums[blockIdx.x] = sum;
}

template <unsigned Degree>
__device__ void emit_norm(RangeRound range, RangeRound norm, Ext tau, unsigned round,
                          RangeState* state, Stage1TreeInput input, Stage1TreeOutput output) {
    const unsigned lane = threadIdx.x;
    Ext q[5]{}, full[6]{};
    NormRound message{};
    if (lane == 0) {
        range = tree_coefficients<Degree>(range);
        q[0] = state->range_claim;
        Ext nonconstant{};
        for (unsigned j = 1; j <= Degree; ++j) {
            q[j] = range.terms[j - 1];
            nonconstant = nonconstant + q[j];
        }
        q[0] = q[0] - tau * nonconstant;
        const Ext constant = state->eq_prefix * (Ext{1, 0} - tau);
        const Ext slope = state->eq_prefix * (times_two(tau) - Ext{1, 0});
        for (unsigned j = 0; j <= Degree; ++j) {
            full[j] = full[j] + constant * q[j];
            full[j + 1] = slope * q[j];
        }
        for (unsigned j = 0; j < 3; ++j) full[j] = full[j] + *input.norm_merge * norm.terms[j];
        message.terms[0] = full[0];
        for (unsigned j = 1; j <= Degree; ++j) message.terms[j] = full[j + 1];
    }
    uint64_t word = 0;
    for (unsigned j = 0; j <= Degree; ++j) {
        const uint64_t lo = lane_word(message.terms[j].c0, 0);
        const uint64_t hi = lane_word(message.terms[j].c1, 0);
        if (lane == 2 * j) word = lo;
        if (lane == 2 * j + 1) word = hi;
    }
    DuplexWarp transcript(state->transcript);
    transcript.absorb_words(word, 2 * (Degree + 1));
    Ext challenge{};
    const bool accepted = transcript.challenge(challenge);
    transcript.store(state->transcript);
    if (lane == 0) {
        Ext q_eval{}, result{}, endpoints = full[0];
        for (unsigned j = 0; j <= Degree + 1; ++j) endpoints = endpoints + full[j];
        if (endpoints.c0 != state->claim.c0 || endpoints.c1 != state->claim.c1 || !accepted) state->invalid = 1;
        for (int j = Degree; j >= 0; --j) q_eval = q_eval * challenge + q[j];
        for (int j = Degree + 1; j >= 0; --j) result = result * challenge + full[j];
        state->range_claim = q_eval;
        state->claim = result;
        state->challenge = challenge;
        state->eq_prefix = state->eq_prefix * eq_coordinate(tau, challenge);
        output.norm_messages[round] = message;
        output.challenges[round] = challenge;
    }
}

template <unsigned Degree>
__global__ void finish_norm(const RangeRound* range, unsigned range_count, const RangeRound* norm,
                             unsigned norm_count, unsigned round, RangeState* state,
                             Stage1TreeInput input, Stage1TreeOutput output) {
    const unsigned i = threadIdx.x;
    __shared__ Ext shared[4 * (threads / 32)];
    const auto range_sum = block_sum<Degree>(i < range_count ? range[i] : RangeRound{}, shared);
    __syncthreads();
    const auto norm_sum = block_sum<3>(i < norm_count ? norm[i] : RangeRound{}, shared);
    if (i < 32) emit_norm<Degree>(range_sum, norm_sum, input.witness.equality_point[round], round, state, input, output);
}

template <bool Quartet>
__global__ void tree_histogram(Stage1TreeInput input, RangeState* state, size_t count,
                               const Ext* low, const Ext* high, Ext* hist) {
    const size_t i = size_t(blockIdx.x) * threads + threadIdx.x;
    const unsigned active = __ballot_sync(0xffffffffu, i < count);
    if (i >= count) return;
    const unsigned classes = input.witness.basis / 2;
    const unsigned pair_count = classes * classes;
    unsigned code = tree_pair(input, Quartet ? 2 * i : i, state);
    if constexpr (Quartet) code = code * pair_count + tree_pair(input, 2 * i + 1, state);
    const unsigned shard = blockIdx.x % shards;
    const unsigned span = Quartet ? pair_count * pair_count : pair_count;
    add_class(active, code, hist + shard * span + code, low[threadIdx.x] * high[blockIdx.x]);
}

template <unsigned Degree, unsigned Lanes, bool Quartet>
__global__ void tree_from_histogram(Stage1TreeInput input, const Node<Lanes>* folded,
                                    const Ext* hist, unsigned span, RangeRound* sums) {
    const unsigned code = blockIdx.x * threads + threadIdx.x;
    RangeRound terms{};
    if (code && code < span) {
        Ext mass{};
        for (unsigned shard = 0; shard < shards; ++shard) mass = mass + hist[shard * span + code];
        if (mass.c0 || mass.c1) {
            const unsigned classes = input.witness.basis / 2;
            if constexpr (Quartet) {
                const unsigned pairs = classes * classes;
                terms = tree_terms<Degree>(input, folded[code / pairs], folded[code % pairs]);
            } else {
                terms = tree_terms<Degree>(input, class_node<Lanes>(input, code / classes),
                                             class_node<Lanes>(input, code % classes));
            }
            for (unsigned j = 0; j < Degree; ++j) terms.terms[j] = terms.terms[j] * mass;
        }
    }
    __shared__ Ext shared[Degree * (threads / 32)];
    const auto sum = block_sum<Degree>(terms, shared);
    if (threadIdx.x == 0) sums[blockIdx.x] = sum;
}

template <unsigned Lanes>
__global__ void tree_fold_pairs(Stage1TreeInput input, RangeState* state, Node<Lanes>* folded) {
    const unsigned i = blockIdx.x * threads + threadIdx.x;
    const unsigned classes = input.witness.basis / 2;
    if (i >= classes * classes) return;
    folded[i] = fold_node(class_node<Lanes>(input, i / classes),
                          class_node<Lanes>(input, i % classes), state->challenge);
}

// The previous row count can be odd, so the right child of its last row
// comes from the implicit class-zero padding.
template <unsigned Lanes, unsigned Mode>
__device__ Node<Lanes> tree_load(Stage1TreeInput input, RangeState* state, size_t i,
                                 size_t live, size_t previous, const Node<Lanes>* pairs,
                                 const Node<Lanes>* old) {
    if (i >= live) return class_node<Lanes>(input, 0);
    if constexpr (Mode == 0) {
        return class_node<Lanes>(input, tree_class(input, i, state));
    } else if constexpr (Mode == 1) {
        return pairs[tree_pair(input, i, state)];
    } else if constexpr (Mode == 2) {
        return fold_node(pairs[tree_pair(input, 2 * i, state)],
                         pairs[tree_pair(input, 2 * i + 1, state)], state->challenge);
    } else {
        const Node<Lanes> right = 2 * i + 1 < previous ? old[2 * i + 1] : class_node<Lanes>(input, 0);
        return fold_node(old[2 * i], right, state->challenge);
    }
}

template <unsigned Degree, unsigned Lanes, unsigned Mode>
__global__ void tree_round(Stage1TreeInput input, RangeState* state, size_t live, size_t previous,
                           const Node<Lanes>* pairs, const Node<Lanes>* old, Node<Lanes>* next,
                           const Ext* low, const Ext* high, RangeRound* sums) {
    const size_t i = (size_t(blockIdx.x) * threads + threadIdx.x) * 2;
    RangeRound terms{};
    if (i < live) {
        const auto left = tree_load<Lanes, Mode>(input, state, i, live, previous, pairs, old);
        const auto right = tree_load<Lanes, Mode>(input, state, i + 1, live, previous, pairs, old);
        if (next) {
            next[i] = left;
            if (i + 1 < live) next[i + 1] = right;
        }
        terms = tree_terms<Degree>(input, left, right);
        for (unsigned j = 0; j < Degree; ++j) terms.terms[j] = terms.terms[j] * low[threadIdx.x];
    }
    __shared__ Ext shared[Degree * (threads / 32)];
    auto sum = block_sum<Degree>(terms, shared);
    if (threadIdx.x == 0) {
        for (unsigned j = 0; j < Degree; ++j) sum.terms[j] = sum.terms[j] * high[blockIdx.x];
        sums[blockIdx.x] = sum;
    }
}

template <unsigned Degree, unsigned Lanes, unsigned Mode>
__global__ void tree_tail(Stage1TreeInput input, Stage1TreeOutput output, RangeState* state,
                          unsigned start, size_t live, size_t previous,
                          const Node<Lanes>* pairs, const Node<Lanes>* source,
                          const Ext* norm_source, size_t norm_live, size_t norm_previous) {
    __shared__ Node<Lanes> rows[tree_tail_size];
    // The optional norm reduces three coefficients, even for a quadratic range leaf.
    constexpr unsigned terms = Lanes == 1 && Degree < 3 ? 3 : Degree;
    __shared__ Ext shared[terms * (threads / 32)];
    __shared__ Ext norms[Lanes == 1 ? tree_tail_size : 1];
    const unsigned i = threadIdx.x;
    unsigned size = 1u << (input.witness.variables - start);
    const bool fused = Lanes == 1 && input.norm_response;
    if (i < size) rows[i] = tree_load<Lanes, Mode>(input, state, i, live, previous, pairs, source);
    if (fused && i < size) {
        norms[i] = start ? norm_folded(norm_source, i, norm_previous, state->challenge)
                         : norm_value(norm_source, i, norm_live);
    }
    __syncthreads();
    for (unsigned r = start; r < input.witness.variables; ++r, size /= 2, live = (live + 1) / 2) {
        RangeRound local{};
        if (2 * i < live) {
            local = tree_terms<Degree>(input, rows[2 * i], rows[2 * i + 1]);
            const Ext eq = eq_table(input.witness.equality_point + r + 1, input.witness.variables - r - 1, i);
            for (unsigned j = 0; j < Degree; ++j) local.terms[j] = local.terms[j] * eq;
        }
        auto sum = block_sum<Degree>(local, shared);
        if constexpr (Lanes == 1) {
            if (fused) {
                __syncthreads();
                const auto local_norm = i < size / 2 ? norm_terms(norms[2 * i], norms[2 * i + 1]) : RangeRound{};
                const auto norm = block_sum<3>(local_norm, shared);
                if (i < 32) emit_norm<Degree>(sum, norm, input.witness.equality_point[r], r, state, input, output);
            }
        }
        if (!fused) {
            if (i == 0) sum = tree_coefficients<Degree>(sum);
            if (i < 32) emit<Degree>(sum, input.witness.equality_point[r], r, state, output);
        }
        __syncthreads();
        Node<Lanes> next{};
        Ext norm_next{};
        if (i < size / 2) next = fold_node(rows[2 * i], rows[2 * i + 1], state->challenge);
        if (fused && i < size / 2) norm_next = fold(norms[2 * i], norms[2 * i + 1], state->challenge);
        __syncthreads();
        if (i < size / 2) rows[i] = next;
        if (fused && i < size / 2) norms[i] = norm_next;
        __syncthreads();
    }
    if (i < 32) DuplexWarp(state->transcript).store(*output.transcript);
    if (i == 0) {
        const auto node = rows[0];
        Ext expected{};
        if constexpr (Lanes == 1) {
            for (int j = Degree; j >= 0; --j) expected = expected * node.values[0] + input.leaf_polynomial[j];
        } else {
            for (unsigned parent = 0; parent < Lanes / Degree; ++parent) {
                Ext product = input.parent_weights[parent];
                for (unsigned j = 0; j < Degree; ++j) product = product * node.values[parent * Degree + j];
                expected = expected + product;
            }
        }
        for (unsigned lane = 0; lane < Lanes; ++lane) output.terminal[lane] = node.values[lane];
        if (fused) {
            *output.norm_evaluation = norms[0];
            expected = state->eq_prefix * expected + *input.norm_merge * square(norms[0]);
        }
        *output.claim = state->claim;
        *output.success = state->invalid == 0 && expected.c0 == state->claim.c0 && expected.c1 == state->claim.c1;
    }
}

}  // namespace

struct Stage1TreePlan {
    cudaGraphExec_t graph{};
    RangeState* state{};
    Ext* low{};
    Ext* high{};
    Ext* histogram{};
    RangeRound* sums[2]{};
    RangeRound* norm_sums[2]{};
    Ext* norm_rows[2]{};
    unsigned char* pairs{};
    unsigned char* rows[2]{};
};

void free_stage1_tree(Stage1TreePlan* plan) {
    if (!plan) return;
    if (plan->graph) cudaGraphExecDestroy(plan->graph);
    void* buffers[] = {plan->state, plan->low, plan->high, plan->histogram, plan->sums[0],
                       plan->sums[1], plan->pairs, plan->rows[0], plan->rows[1],
                       plan->norm_sums[0], plan->norm_sums[1], plan->norm_rows[0], plan->norm_rows[1]};
    for (void* ptr : buffers) if (ptr) scratch_release(ptr);
    delete plan;
}

namespace {

size_t tree_live(Stage1TreeInput input, unsigned round) {
    const size_t width = size_t{1} << round;
    return (input.witness.live_digits + width - 1) / width;
}

size_t norm_live(Stage1TreeInput input, unsigned round) {
    const size_t width = size_t{1} << round;
    return (input.norm_response_len + width - 1) / width;
}

template <unsigned Degree>
const RangeRound* tree_reduce(RangeRound* const (&sums)[2], unsigned& count, cudaStream_t stream) {
    unsigned slot = 0;
    while (count > threads) {
        const unsigned grid = blocks_for(count);
        reduce<Degree><<<grid, threads, 0, stream>>>(sums[slot], count, sums[1 - slot]);
        count = grid;
        slot = 1 - slot;
    }
    return sums[slot];
}

__global__ void tree_eq_factors(const Ext* point, Ext* low, Ext* high,
                                unsigned high_bits, unsigned blocks) {
    const size_t i = size_t(blockIdx.x) * threads + threadIdx.x;
    if (i < threads) low[i] = eq_table(point, 8, i);
    if (i < blocks) high[i] = eq_table(point + 8, high_bits, i);
}

void tree_eq(Stage1TreePlan& plan, Stage1TreeInput input, unsigned round, unsigned blocks,
             cudaStream_t stream) {
    const unsigned remaining = input.witness.variables - round - 1;
    tree_eq_factors<<<std::max(1u, blocks_for(blocks)), threads, 0, stream>>>(
        input.witness.equality_point + round + 1, plan.low, plan.high, remaining - 8, blocks);
}

cudaError_t allocate_tree(Stage1TreePlan& plan, Stage1TreeInput input, unsigned lanes) {
    const size_t row_bytes = sizeof(Ext) * lanes;
    const size_t domain = size_t{1} << input.witness.variables;
    const unsigned class_count = input.witness.basis / 2;
    const unsigned pair_count = class_count * class_count;
    const bool large = domain > tree_tail_size;
    const bool quartets = domain > 2 * tree_tail_size && class_count == 8;
    const unsigned span = quartets ? pair_count * pair_count : pair_count;
    const unsigned explicit_blocks = std::max(1u, blocks_for((tree_live(input, 0) + 1) / 2));
    const unsigned sum_count = std::max(explicit_blocks, blocks_for(span));
    cudaError_t status;
    if ((status = allocate(plan.state, 1)) != cudaSuccess ||
        (status = allocate(plan.low, large ? threads : 0)) != cudaSuccess ||
        (status = allocate(plan.high, large ? explicit_blocks : 0)) != cudaSuccess ||
        (status = allocate(plan.histogram, large ? span * shards : 0)) != cudaSuccess ||
        (status = allocate(plan.sums[0], large ? sum_count : 0)) != cudaSuccess ||
        (status = allocate(plan.sums[1], large && sum_count > threads ? blocks_for(sum_count) : 0)) != cudaSuccess ||
        (status = allocate(plan.pairs, large ? pair_count * row_bytes : 0)) != cudaSuccess ||
        (status = allocate(plan.rows[0], domain > 4 * tree_tail_size ? tree_live(input, 2) * row_bytes : 0)) != cudaSuccess ||
        (status = allocate(plan.rows[1], domain > 8 * tree_tail_size ? tree_live(input, 3) * row_bytes : 0)) != cudaSuccess) return status;
    if (large && input.norm_response) {
        const unsigned blocks = std::max(1u, blocks_for((norm_live(input, 0) + 1) / 2));
        if ((status = allocate(plan.norm_sums[0], blocks)) != cudaSuccess ||
            (status = allocate(plan.norm_sums[1], blocks > threads ? blocks_for(blocks) : 0)) != cudaSuccess ||
            (status = allocate(plan.norm_rows[0], domain > 2 * tree_tail_size ? norm_live(input, 1) : 0)) != cudaSuccess ||
            (status = allocate(plan.norm_rows[1], domain > 4 * tree_tail_size ? norm_live(input, 2) : 0)) != cudaSuccess) return status;
    }
    return cudaSuccess;
}

template <unsigned Degree, unsigned Lanes>
cudaError_t record_tree(Stage1TreePlan& plan, Stage1TreeInput input, Stage1TreeOutput output,
                        cudaStream_t stream) {
    using Row = Node<Lanes>;
    const size_t domain = size_t{1} << input.witness.variables;
    const unsigned class_count = input.witness.basis / 2;
    const unsigned pair_count = class_count * class_count;
    const bool quartets = domain > 2 * tree_tail_size && class_count == 8;
    const unsigned span = quartets ? pair_count * pair_count : pair_count;
    cudaError_t status = cudaSuccess;
    auto* pairs = reinterpret_cast<Row*>(plan.pairs);
    init_tree<<<1, 32, 0, stream>>>(input, output, plan.state);
    const Row* old = nullptr;
    const Ext* norm_old = input.norm_response;
    unsigned round = 0;
    for (; input.witness.variables - round > tree_tail_bits; ++round) {
        const size_t live = tree_live(input, round);
        const unsigned blocks = std::max(1u, blocks_for((live + 1) / 2));
        unsigned count = blocks;
        tree_eq(plan, input, round, blocks, stream);
        auto* next = round < 2 ? nullptr : reinterpret_cast<Row*>(plan.rows[round % 2]);
        if (round == 0 || (round == 1 && quartets)) {
            const unsigned codes = round == 0 ? pair_count : span;
            status = cudaMemsetAsync(plan.histogram, 0, codes * shards * sizeof(Ext), stream);
            if (status != cudaSuccess) break;
            count = blocks_for(codes);
            if (round == 0) {
                tree_histogram<false><<<blocks, threads, 0, stream>>>(input, plan.state, (live + 1) / 2, plan.low, plan.high, plan.histogram);
                tree_from_histogram<Degree, Lanes, false><<<count, threads, 0, stream>>>(input, pairs, plan.histogram, codes, plan.sums[0]);
            } else {
                tree_histogram<true><<<blocks, threads, 0, stream>>>(input, plan.state, (live + 1) / 2, plan.low, plan.high, plan.histogram);
                tree_from_histogram<Degree, Lanes, true><<<count, threads, 0, stream>>>(input, pairs, plan.histogram, codes, plan.sums[0]);
            }
        } else if (round == 1) {
            tree_round<Degree, Lanes, 1><<<blocks, threads, 0, stream>>>(input, plan.state, live, 0, pairs, nullptr, nullptr, plan.low, plan.high, plan.sums[0]);
        } else if (round == 2) {
            tree_round<Degree, Lanes, 2><<<blocks, threads, 0, stream>>>(input, plan.state, live, 0, pairs, nullptr, next, plan.low, plan.high, plan.sums[0]);
        } else {
            tree_round<Degree, Lanes, 3><<<blocks, threads, 0, stream>>>(input, plan.state, live, tree_live(input, round - 1), pairs, old, next, plan.low, plan.high, plan.sums[0]);
        }
        const auto* reduced = tree_reduce<Degree>(plan.sums, count, stream);
        if (input.norm_response) {
            const size_t live_norm = norm_live(input, round);
            unsigned norm_count = std::max(1u, blocks_for((live_norm + 1) / 2));
            Ext* norm_next = round == 0 ? nullptr : plan.norm_rows[(round - 1) % 2];
            collect_norm<<<norm_count, threads, 0, stream>>>(norm_old, norm_next, live_norm,
                round ? norm_live(input, round - 1) : 0, round, plan.state, plan.norm_sums[0]);
            const auto* norm_reduced = tree_reduce<3>(plan.norm_sums, norm_count, stream);
            finish_norm<Degree><<<1, threads, 0, stream>>>(reduced, count, norm_reduced, norm_count, round, plan.state, input, output);
            if (norm_next) norm_old = norm_next;
        } else {
            finish_tree<Degree><<<1, threads, 0, stream>>>(reduced, count, input.witness.equality_point, round, plan.state, output);
        }
        if (round == 0) tree_fold_pairs<Lanes><<<blocks_for(pair_count), threads, 0, stream>>>(input, plan.state, pairs);
        old = next;
    }
    if (status == cudaSuccess) {
        const size_t live = tree_live(input, round);
        const size_t live_norm = norm_live(input, round);
        const size_t prior_norm = round ? norm_live(input, round - 1) : 0;
        if (round == 0) tree_tail<Degree, Lanes, 0><<<1, threads, 0, stream>>>(input, output, plan.state, round, live, 0, nullptr, nullptr, norm_old, live_norm, prior_norm);
        else if (round == 1) tree_tail<Degree, Lanes, 1><<<1, threads, 0, stream>>>(input, output, plan.state, round, live, 0, pairs, nullptr, norm_old, live_norm, prior_norm);
        else if (round == 2) tree_tail<Degree, Lanes, 2><<<1, threads, 0, stream>>>(input, output, plan.state, round, live, 0, pairs, nullptr, norm_old, live_norm, prior_norm);
        else tree_tail<Degree, Lanes, 3><<<1, threads, 0, stream>>>(input, output, plan.state, round, live, tree_live(input, round - 1), pairs, old, norm_old, live_norm, prior_norm);
    }
    const auto launch = cudaGetLastError();
    return status == cudaSuccess ? launch : status;
}

}  // namespace

cudaError_t prepare_stage1_tree(Stage1TreePlan** result, Stage1TreeInput input, unsigned max_lanes) {
    auto* plan = new (std::nothrow) Stage1TreePlan{};
    if (!plan) return cudaErrorMemoryAllocation;
    const auto status = allocate_tree(*plan, input, max_lanes);
    if (status == cudaSuccess) *result = plan;
    else free_stage1_tree(plan);
    return status;
}

cudaError_t record_stage1_tree(Stage1TreePlan* plan, Stage1TreeInput input,
                              Stage1TreeOutput output, cudaStream_t stream) {
    if (!input.arity && input.witness.basis == 4) return record_tree<2, 1>(*plan, input, output, stream);
    if (!input.arity) return record_tree<4, 1>(*plan, input, output, stream);
    if (input.lanes == 2) return record_tree<2, 2>(*plan, input, output, stream);
    if (input.lanes == 4) return record_tree<4, 4>(*plan, input, output, stream);
    return record_tree<4, 8>(*plan, input, output, stream);
}

cudaError_t build_stage1_tree(Stage1TreePlan** result, Stage1TreeInput input, Stage1TreeOutput output) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    const auto& witness = input.witness;
    if (witness.basis < 4 || witness.basis > 64 || (witness.basis & (witness.basis - 1)) ||
        witness.variables == 0 || witness.variables > 32 || !witness.digit_bits || witness.digit_bits > 8 ||
        witness.live_digits > (size_t{1} << witness.variables) || (witness.live_digits && !witness.digits) ||
        !witness.equality_point || !witness.transcript || !input.claim || !output.messages ||
        !output.challenges || !output.terminal || !output.claim || !output.transcript || !output.success) {
        return cudaErrorInvalidValue;
    }
    const bool leaf = input.arity == 0 && input.lanes == 1 && input.leaf_polynomial;
    const bool product = ((input.arity == 2 && input.lanes == 2) ||
                         (input.arity == 4 && (input.lanes == 4 || input.lanes == 8))) &&
                         input.class_nodes && input.parent_weights;
    if (!leaf && !product) return cudaErrorInvalidValue;
    if (input.norm_response) {
        if (!leaf || !input.norm_response_len ||
            input.norm_response_len > (size_t{1} << witness.variables) || !input.norm_range_claim ||
            !input.norm_merge || !output.norm_messages || !output.norm_evaluation) return cudaErrorInvalidValue;
    } else if (input.norm_response_len || input.norm_range_claim || input.norm_merge ||
               output.norm_messages || output.norm_evaluation) {
        return cudaErrorInvalidValue;
    }
    Stage1TreePlan* plan = nullptr;
    auto status = prepare_stage1_tree(&plan, input, input.lanes);
    cudaStream_t stream = nullptr;
    if (status == cudaSuccess) status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (status == cudaSuccess) status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (status == cudaSuccess) {
        status = record_stage1_tree(plan, input, output, stream);
        cudaGraph_t graph = nullptr;
        const auto end = cudaStreamEndCapture(stream, &graph);
        if (status == cudaSuccess) status = end;
        if (status == cudaSuccess) status = cudaGraphInstantiate(&plan->graph, graph, 0);
        if (graph) cudaGraphDestroy(graph);
    }
    if (stream) cudaStreamDestroy(stream);
    if (status == cudaSuccess) *result = plan;
    else free_stage1_tree(plan);
    return status;
}

cudaError_t launch_stage1_tree(const Stage1TreePlan* plan, cudaStream_t stream) {
    return plan ? cudaGraphLaunch(plan->graph, stream) : cudaErrorInvalidValue;
}

}  // namespace akita_cuda
