#include "eor.cuh"
#include "duplex.cuh"
#include "kernel_common.cuh"
#include "opening_kernels.cuh"
#include "proof_wire.cuh"

#include <algorithm>
#include <new>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 256, max_blocks = 1024, window_bits = 8;
constexpr Ext one{1, 0};

struct Entry { Ext value, factor; };

struct Totals {
    Ext a, b, c;

    __device__ Totals operator+(Totals rhs) const { return {a + rhs.a, b + rhs.b, c + rhs.c}; }
};

unsigned grid(size_t n) {
    return unsigned(std::min<size_t>(max_blocks, (n + threads - 1) / threads));
}

__device__ Ext warp_sum(Ext value) {
    return {warp_field_sum(0xffffffffu, value.c0), warp_field_sum(0xffffffffu, value.c1)};
}

__device__ Totals block_sum(Totals value, Totals* warps) {
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    value = {warp_sum(value.a), warp_sum(value.b), warp_sum(value.c)};
    if (!lane) warps[warp] = value;
    __syncthreads();
    if (!warp) {
        value = lane < threads / 32 ? warps[lane] : Totals{};
        value = {warp_sum(value.a), warp_sum(value.b), warp_sum(value.c)};
    }
    return value;
}

__device__ uint64_t from_digit(int digit) {
    return digit < 0 ? modulus - uint64_t(-digit) : uint64_t(digit);
}

__device__ Ext scale(Ext w, uint64_t x) {
    return {reduce(wide(w.c0, x)), reduce(wide(w.c1, x))};
}

__device__ bool equal(Ext a, Ext b) { return a.c0 == b.c0 && a.c1 == b.c1; }

__device__ void absorb(DuplexWarp& transcript, Ext x) {
    transcript.absorb_words(threadIdx.x == 0 ? x.c0 : x.c1, 2);
}

// A table per eight-coordinate window avoids recomputing the full equality
// polynomial independently for each tail entry.
__global__ void equality_windows(const Ext* point, unsigned bits, Ext* windows, const unsigned* prior_success) {
    if (prior_success && !*prior_success) return;
    const unsigned start = blockIdx.x * window_bits;
    const unsigned width = min(window_bits, bits - start);
    if (threadIdx.x < (1u << width))
        windows[blockIdx.x * threads + threadIdx.x] = eq_table(point + start, width, threadIdx.x);
}

__global__ void prepare_tables(EorInput input, unsigned windows, const Ext* eq, Entry* entries,
                               Totals* sums) {
    if (input.prior_success && !*input.prior_success) return;
    __shared__ Totals warps[threads / 32];
    Totals sum{};
    const size_t len = size_t{1} << (input.variables - 1);
    for (size_t i = blockIdx.x * threads + threadIdx.x; i < len; i += gridDim.x * threads) {
        const auto digits = read_digit_pair(Stage1Input{input.digits, nullptr, nullptr,
                                                        input.live_digits, input.digit_bits, 0, 0}, 2 * i);
        const Ext value{from_digit(digits.left), from_digit(digits.right)};
        Ext weight = one;
        size_t tail = i;
        for (unsigned w = 0; w < windows; ++w, tail >>= window_bits)
            weight = weight * eq[w * threads + (tail & (threads - 1))];
        entries[i] = {value, weight};
        sum.a = sum.a + scale(weight, value.c0);
        sum.b = sum.b + scale(weight, value.c1);
    }
    sum = block_sum(sum, warps);
    if (!threadIdx.x) sums[blockIdx.x] = sum;
}

__global__ void bind_partials(EorInput input, const Totals* sums, unsigned count, EorRecords* out) {
    if (input.prior_success && !*input.prior_success) {
        if (!threadIdx.x) out->success = out->proof_size = 0;
        return;
    }
    __shared__ Totals warps[threads / 32];
    Totals total{};
    for (unsigned i = threadIdx.x; i < count; i += threads) total = total + sums[i];
    total = block_sum(total, warps);
    if (threadIdx.x >= 32) return;
    const Ext left{lane_word(total.a.c0, 0), lane_word(total.a.c1, 0)};
    const Ext right{lane_word(total.b.c0, 0), lane_word(total.b.c1, 0)};
    const bool valid = input.transcript->absorb <= 17 && input.transcript->squeeze <= 17
        && equal(fold(left, right, input.point[0]), *input.opening);
    if (!threadIdx.x) {
        out->success = valid;
        out->proof_size = 0;
        out->partials[0] = left;
        out->partials[1] = right;
    }
    if (!valid) return;
    DuplexWarp transcript(*input.transcript);
    absorb(transcript, *input.opening);
    absorb(transcript, left);
    absorb(transcript, right);
    transcript.store(out->transcript);
    if (!threadIdx.x) {
        encode_extension(out->proof, left);
        encode_extension(out->proof + 16, right);
        out->proof_size = 32;
    }
}

__global__ void bind_eta(EorRecords* out, unsigned work) {
    if (!out->success) return;
    const unsigned offset = work ? encode_nonce(out->proof, out->proof_size, out->nonce) : out->proof_size;
    DuplexWarp transcript(out->transcript);
    Ext eta;
    const bool ok = transcript.challenge(eta);
    if (!ok) {
        if (!threadIdx.x) out->success = 0;
        return;
    }
    const Ext a = out->partials[0], b = out->partials[1];
    const Ext claim = fold({a.c0, b.c0}, {a.c1, b.c1}, eta);
    absorb(transcript, claim);
    transcript.store(out->transcript);
    if (!threadIdx.x) {
        out->eta = eta;
        out->input_claim = claim;
        out->final_claim = claim;
        out->proof_size = offset;
    }
}

__device__ Entry bind(Entry a, Entry b, Ext r) {
    return {fold(a.value, b.value, r), fold(a.factor, b.factor, r)};
}

template<bool first>
__global__ void round_products(const Entry* input, Entry* folded, size_t pairs, unsigned round,
                               const EorRecords* out, Totals* sums) {
    if (!out->success) return;
    __shared__ Totals warps[threads / 32];
    Totals sum{};
    for (size_t i = blockIdx.x * threads + threadIdx.x; i < pairs; i += gridDim.x * threads) {
        Entry a, b;
        if constexpr (first) {
            a = input[2 * i];
            b = input[2 * i + 1];
            a.factor = scale(one - out->eta, a.factor.c0) + scale(out->eta, a.factor.c1);
            b.factor = scale(one - out->eta, b.factor.c0) + scale(out->eta, b.factor.c1);
            folded[2 * i] = a;
            folded[2 * i + 1] = b;
        } else {
            const Ext r = out->point[round - 1];
            a = bind(input[4 * i], input[4 * i + 1], r);
            b = bind(input[4 * i + 2], input[4 * i + 3], r);
            folded[2 * i] = a;
            folded[2 * i + 1] = b;
        }
        sum = sum + Totals{a.value * a.factor, b.value * b.factor,
                           (b.value - a.value) * (b.factor - a.factor)};
    }
    sum = block_sum(sum, warps);
    if (!threadIdx.x) sums[blockIdx.x] = sum;
}

__device__ void publish_round(Totals total, unsigned round, EorRecords* out) {
    const Ext constant{lane_word(total.a.c0, 0), lane_word(total.a.c1, 0)};
    const Ext at_one{lane_word(total.b.c0, 0), lane_word(total.b.c1, 0)};
    const Ext quadratic{lane_word(total.c.c0, 0), lane_word(total.c.c1, 0)};
    DuplexWarp transcript(out->transcript);
    absorb(transcript, constant);
    absorb(transcript, quadratic);
    Ext challenge;
    const bool ok = transcript.challenge(challenge);
    transcript.store(out->transcript);
    if (!threadIdx.x) {
        out->success = ok && equal(out->final_claim, constant + at_one);
        if (!out->success) return;
        out->final_claim = constant + challenge * (at_one - constant - quadratic + challenge * quadratic);
        out->point[round] = challenge;
        encode_extension(out->proof + out->proof_size, constant);
        encode_extension(out->proof + out->proof_size + 16, quadratic);
        out->proof_size += 32;
    }
}

__global__ void emit_round(const Totals* sums, unsigned count, unsigned round, EorRecords* out) {
    if (!out->success) return;
    __shared__ Totals warps[threads / 32];
    Totals total{};
    for (unsigned i = threadIdx.x; i < count; i += threads) total = total + sums[i];
    total = block_sum(total, warps);
    if (threadIdx.x < 32) publish_round(total, round, out);
}

__device__ void publish_final(Entry eval, unsigned rounds, unsigned ring_bits, EorRecords* out) {
    const Ext final_claim = eval.value * eval.factor;
    DuplexWarp transcript(out->transcript);
    absorb(transcript, final_claim);
    transcript.store(out->transcript);
    if (!threadIdx.x) {
        out->success = equal(final_claim, out->final_claim);
        if (!out->success) return;
        out->packed_evaluation = eval.value;
        out->factor = eval.factor;
        encode_extension(out->proof + out->proof_size, final_claim);
        out->proof_size += 16;
        for (unsigned i = rounds; i >= ring_bits; --i) out->point[i] = out->point[i - 1];
        out->point[ring_bits - 1] = {};
    }
}

__global__ void finish(const Entry* input, unsigned rounds, unsigned ring_bits, EorRecords* out) {
    if (!out->success) return;
    const Entry eval = rounds ? bind(input[0], input[1], out->point[rounds - 1])
                              : Entry{input[0].value, one - out->eta};
    publish_final(eval, rounds, ring_bits, out);
}

// Once the whole folded table fits in one block, retain it in shared memory.
// Every round uses the same proof message and duplex as the large-table path.
__global__ void finish_small(const Entry* input, unsigned count, unsigned first_round,
                             unsigned rounds, unsigned ring_bits, EorRecords* out) {
    if (!out->success) return;
    __shared__ Entry table[threads];
    __shared__ Totals warps[threads / 32];
    const unsigned lane = threadIdx.x;
    if (lane < count) table[lane] = bind(input[2 * lane], input[2 * lane + 1], out->point[first_round - 1]);
    __syncthreads();
    for (unsigned round = first_round; round < rounds; ++round) {
        const unsigned pairs = count / 2;
        Entry a{}, b{};
        Totals partial{};
        if (lane < pairs) {
            a = table[2 * lane];
            b = table[2 * lane + 1];
            partial = {a.value * a.factor, b.value * b.factor, (b.value - a.value) * (b.factor - a.factor)};
        }
        const auto sum = block_sum(partial, warps);
        if (lane < 32) publish_round(sum, round, out);
        __syncthreads();
        if (!out->success) return;
        if (lane < pairs) table[lane] = bind(a, b, out->point[round]);
        __syncthreads();
        count = pairs;
    }
    if (lane < 32) publish_final(table[0], rounds, ring_bits, out);
}

} // namespace

struct EorPlan {
    EorInput input;
    EorRecords* output;
    Entry* first{}, *second{};
    Ext* windows{};
    Totals* sums{};
    GrindWork* grind{};
    unsigned grind_blocks{};
};

cudaError_t prepare_eor(EorPlan** result, EorInput input, EorRecords* output) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    if (!output || !input.digits || !input.point || !input.opening || !input.transcript ||
        !input.variables || input.variables > 32 || !input.ring_bits || input.ring_bits > input.variables ||
        !input.live_digits || input.live_digits > (size_t{1} << input.variables) ||
        !input.digit_bits || input.digit_bits > 8 || input.point_work > 57)
        return cudaErrorInvalidValue;
    auto* plan = new (std::nothrow) EorPlan{input, output};
    if (!plan) return cudaErrorMemoryAllocation;
    const size_t len = size_t{1} << (input.variables - 1);
    const unsigned windows = (input.variables - 1 + window_bits - 1) / window_bits;
    auto status = cudaMalloc(&plan->first, len * sizeof(Entry));
    if (status == cudaSuccess && len > 2 * threads) status = cudaMalloc(&plan->second, len / 2 * sizeof(Entry));
    if (status == cudaSuccess && windows) status = cudaMalloc(&plan->windows, windows * threads * sizeof(Ext));
    if (status == cudaSuccess) status = cudaMalloc(&plan->sums, grid(len) * sizeof(Totals));
    if (status == cudaSuccess && input.point_work > single_block_grind_bits) {
        int device, sms;
        status = cudaGetDevice(&device);
        if (status == cudaSuccess) status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        if (status == cudaSuccess) status = cudaMalloc(&plan->grind, sizeof(GrindWork));
        if (status == cudaSuccess) plan->grind_blocks = unsigned(sms) * 4;
    }
    if (status == cudaSuccess) *result = plan;
    else free_eor(plan);
    return status;
}

cudaError_t record_eor(const EorPlan* plan, cudaStream_t stream) {
    if (!plan) return cudaErrorInvalidValue;
    const auto input = plan->input;
    auto* out = plan->output;
    const unsigned rounds = input.variables - 1;
    const size_t len = size_t{1} << rounds;
    const unsigned windows = (rounds + window_bits - 1) / window_bits;
    if (windows) equality_windows<<<windows, threads, 0, stream>>>(input.point + 1, rounds, plan->windows, input.prior_success);
    prepare_tables<<<grid(len), threads, 0, stream>>>(input, windows, plan->windows, plan->first, plan->sums);
    bind_partials<<<1, threads, 0, stream>>>(input, plan->sums, grid(len), out);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    status = record_grind(&out->transcript, input.point_work, plan->grind_blocks, plan->grind,
                          &out->nonce, &out->success, stream);
    if (status != cudaSuccess) return status;
    bind_eta<<<1, 32, 0, stream>>>(out, input.point_work);
    auto* read = plan->first;
    auto* write = plan->second;
    if (rounds) {
        const unsigned blocks = grid(len / 2);
        round_products<true><<<blocks, threads, 0, stream>>>(read, read, len / 2, 0, out, plan->sums);
        emit_round<<<1, threads, 0, stream>>>(plan->sums, blocks, 0, out);
    }
    for (unsigned round = 1; round < rounds; ++round) {
        const size_t pairs = len >> (round + 1);
        if (2 * pairs <= threads) {
            finish_small<<<1, threads, 0, stream>>>(read, unsigned(2 * pairs), round, rounds, input.ring_bits, out);
            return cudaGetLastError();
        }
        const unsigned blocks = grid(pairs);
        round_products<false><<<blocks, threads, 0, stream>>>(read, write, pairs, round, out, plan->sums);
        emit_round<<<1, threads, 0, stream>>>(plan->sums, blocks, round, out);
        std::swap(read, write);
    }
    finish<<<1, 32, 0, stream>>>(read, rounds, input.ring_bits, out);
    return cudaGetLastError();
}

void free_eor(EorPlan* plan) {
    if (!plan) return;
    if (plan->first) cudaFree(plan->first);
    if (plan->second) cudaFree(plan->second);
    if (plan->windows) cudaFree(plan->windows);
    if (plan->sums) cudaFree(plan->sums);
    if (plan->grind) cudaFree(plan->grind);
    delete plan;
}

} // namespace akita_cuda
