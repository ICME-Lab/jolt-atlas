#include "lookup-row.cuh"
#include "duplex.cuh"
#include "proof_wire.cuh"

#include <algorithm>

namespace qwen_cuda {
namespace {

constexpr unsigned threads = 128;
constexpr unsigned max_blocks = 2048;
constexpr unsigned max_degree = 5;

struct Samples { Ext sum[max_degree]{}; };
struct State { Ext scale, claim; };

__device__ Ext equality(const Ext* point, unsigned bits, size_t i) {
    Ext value = one;
    for (unsigned bit = 0; bit < bits; ++bit, i >>= 1)
        value = value * ((i & 1) ? point[bit] : one - point[bit]);
    return value;
}

__device__ Ext warp_sum(Ext v) {
    for (unsigned bit = 16; bit; bit >>= 1)
        v = v + Ext{__shfl_down_sync(0xffffffffu, v.c0, bit), __shfl_down_sync(0xffffffffu, v.c1, bit)};
    return v;
}

__global__ void initialize(LookupRowInput input, LookupRowOutput output, State* state) {
    const unsigned i = threadIdx.x;
    if (!i) *state = {one, *input.claim};
    if (i < input.chunks * 16) output.lane_tables[i] = equality(input.address_point + i / 16 * 4, 4, i % 16);
}

__global__ void eq_tables(const Ext* anchor, unsigned lo, unsigned hi, Ext* low, Ext* high) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (1u << lo)) low[i] = equality(anchor, lo, i);
    if (i < (1u << hi)) high[i] = equality(anchor + lo, hi, i);
}

__device__ Ext initial(LookupRowInput in, const Ext* tables, unsigned chunk, size_t i) {
    const unsigned key = i < in.live ? in.keys[chunk * in.live + i] : 0;
    return key < 16 ? tables[chunk * 16 + key] : Ext{};
}

__global__ void partial(LookupRowInput in, const Ext* tables, const Ext* low, const Ext* high,
                        size_t low_count, size_t pairs, const Ext* folded, Samples* out) {
    const unsigned lane = threadIdx.x % 32, w = threadIdx.x / 32;
    __shared__ Ext warp[threads / 32][max_degree];
    ProductSum weighted[max_degree];
    for (size_t i = size_t(blockIdx.x) * threads + threadIdx.x; i < pairs; i += size_t(gridDim.x) * threads) {
        Samples products;
        for (unsigned s = 0; s <= in.chunks; ++s) products.sum[s] = one;
        for (unsigned c = 0; c < in.chunks; ++c) {
            const Ext a = folded ? folded[c * 2 * pairs + 2 * i] : initial(in, tables, c, 2 * i);
            const Ext b = folded ? folded[c * 2 * pairs + 2 * i + 1] : initial(in, tables, c, 2 * i + 1);
            const Ext difference = b - a;
            products.sum[0] = products.sum[0] * a;
            Ext at = b + difference;
            for (unsigned s = 1; s <= in.chunks; ++s) {
                products.sum[s] = products.sum[s] * at;
                at = at + difference;
            }
        }
        const Ext eq = low[i & (low_count - 1)] * high[i / low_count];
        for (unsigned s = 0; s <= in.chunks; ++s) weighted[s].add(eq, products.sum[s]);
    }
    for (unsigned s = 0; s <= in.chunks; ++s) {
        const auto v = warp_sum(weighted[s].value());
        if (!lane) warp[w][s] = v;
    }
    __syncthreads();
    if (w) return;
    Samples result;
    for (unsigned s = 0; s <= in.chunks; ++s)
        result.sum[s] = warp_sum(lane < threads / 32 ? warp[lane][s] : Ext{});
    if (!lane) out[blockIdx.x] = result;
}

__global__ void round_finish(LookupRowInput in, LookupRowOutput out, State* state,
                             const Samples* partials, unsigned count, unsigned round) {
    const unsigned lane = threadIdx.x;
    const unsigned degree = in.chunks + 1;
    const Ext anchor = in.row_anchor[round], table = *in.table_value;
    Ext local{};
    // A warp reduces each sample; pass their canonical words to the duplex.
    Ext samples[max_degree];
    for (unsigned j = 0; j < degree; ++j) {
        local = zero;
        for (unsigned i = lane; i < count; i += 32) local = local + partials[i].sum[j];
        local = warp_sum(local);
        const Ext sum{akita_cuda::lane_word(local.c0, 0), akita_cuda::lane_word(local.c1, 0)};
        const Ext t{j ? j + 1 : 0, 0};
        samples[j] = sum * table * state->scale * akita_cuda::fold(one - anchor, anchor, t);
    }
    akita_cuda::DuplexWarp transcript(*in.transcript);
    const auto sample = lane < 2 * degree ? samples[lane / 2] : Ext{};
    transcript.absorb_words(lane & 1 ? sample.c1 : sample.c0, 2 * degree);
    Ext r{};
    const bool valid = transcript.challenge(r);
    transcript.store(*in.transcript);
    if (lane) return;
    out.point[round] = r;
    *out.valid &= unsigned(valid);
    auto* frame = out.proof + size_t(round) * 16 * degree;
    Ext differences[max_degree + 1];
    differences[0] = samples[0];
    differences[1] = state->claim - samples[0];
    for (unsigned j = 0; j < degree; ++j) {
        akita_cuda::encode_extension(frame + 16 * j, samples[j]);
        if (j) differences[j + 1] = samples[j];
    }
    state->claim = differences[0];
    Ext binomial = one;
    constexpr uint64_t inv[]{1, (uint64_t{1} << 63) - 29, 6148914691236517186ull,
        13835058055282163668ull, 7378697629483820623ull};
    for (unsigned j = 1; j <= degree; ++j) {
        for (unsigned i = 0; i <= degree - j; ++i)
            differences[i] = differences[i + 1] - differences[i];
        binomial = binomial * (r - Ext{j - 1, 0}) * Ext{inv[j - 1], 0};
        state->claim = state->claim + binomial * differences[0];
    }
    state->scale = state->scale * akita_cuda::fold(one - anchor, anchor, r);
}

__global__ void fold_rows(LookupRowInput input, LookupRowOutput output, const Ext* before,
                          Ext* after, size_t pairs, unsigned round) {
    const unsigned c = blockIdx.y;
    const Ext r = output.point[round];
    for (size_t i = size_t(blockIdx.x) * threads + threadIdx.x; i < pairs; i += size_t(gridDim.x) * threads) {
        const Ext lo = before ? before[c * 2 * pairs + 2 * i] : initial(input, output.lane_tables, c, 2 * i);
        const Ext hi = before ? before[c * 2 * pairs + 2 * i + 1] : initial(input, output.lane_tables, c, 2 * i + 1);
        after[c * pairs + i] = akita_cuda::fold(lo, hi, r);
    }
}

__global__ void finish(LookupRowInput in, LookupRowOutput out, const State* state, const Ext* folded) {
    const unsigned lane = threadIdx.x;
    // Evaluate the public padding interval without materializing weights.
    Ext prefix = one, padding{};
    const size_t rows = size_t{1} << in.row_variables;
    if (in.live != rows) {
        for (unsigned i = in.row_variables; i-- > 0;) {
            const Ext r = out.point[i];
            if ((in.live >> i) & 1) prefix = prefix * r;
            else {
                padding = padding + prefix * r;
                prefix = prefix * (one - r);
            }
        }
        padding = padding + prefix;
    }
    const unsigned chunk = lane / 2;
    const Ext value = chunk < in.chunks ?
        (folded ? folded[chunk] : initial(in, out.lane_tables, chunk, 0)) : Ext{};
    if (chunk < in.chunks && !(lane & 1)) {
        auto* frame = out.proof + size_t(in.row_variables) * 16 * (in.chunks + 1);
        akita_cuda::encode_extension(frame + 16 * chunk, value);
        out.values[chunk] = value - padding * out.lane_tables[16 * chunk];
    }
    akita_cuda::DuplexWarp channel(*in.transcript);
    channel.absorb_words(lane & 1 ? value.c1 : value.c0, 2 * in.chunks);
    channel.store(*in.transcript);
    Ext relation = *in.table_value * state->scale;
    for (unsigned c = 0; c < in.chunks; ++c)
        relation = relation * Ext{akita_cuda::lane_word(value.c0, 2 * c), akita_cuda::lane_word(value.c1, 2 * c)};
    if (!lane) *out.valid &= unsigned(is_zero(relation - state->claim));
}

bool supported(unsigned vars, unsigned chunks) { return vars <= 30 && chunks && chunks <= 4; }

} // namespace

size_t lookup_row_workspace_bytes(unsigned vars, unsigned chunks) {
    if (!supported(vars, chunks)) return 0;
    const unsigned lo = vars / 2, hi = vars ? (vars - 1) / 2 : 0;
    return sizeof(State) + sizeof(Samples) * max_blocks + sizeof(Ext) * (
        (size_t{1} << lo) + (size_t{1} << hi) +
        (vars ? size_t(chunks) << (vars - 1) : 0) + (vars > 1 ? size_t(chunks) << (vars - 2) : 0));
}

size_t lookup_row_proof_bytes(unsigned vars, unsigned chunks) {
    return supported(vars, chunks) ? 16ull * (vars * (chunks + 1) + chunks) : 0;
}

cudaError_t record_lookup_rows(LookupRowInput input, LookupRowOutput output,
                               void* workspace, size_t bytes, cudaStream_t stream) {
    const auto need = lookup_row_workspace_bytes(input.row_variables, input.chunks);
    if (!need || !workspace || uintptr_t(workspace) % alignof(Ext) || bytes < need || !input.keys || !input.live ||
        input.live > (size_t{1} << input.row_variables) || !input.address_point ||
        (input.row_variables && (!input.row_anchor || !output.point)) ||
        !input.table_value || !input.claim || !input.transcript || !output.proof ||
        !output.lane_tables || !output.values || !output.valid) return cudaErrorInvalidValue;
    auto* state = static_cast<State*>(workspace);
    auto* parts = reinterpret_cast<Samples*>(state + 1);
    auto* low = reinterpret_cast<Ext*>(parts + max_blocks);
    auto* high = low + (size_t{1} << (input.row_variables / 2));
    auto* first = high + (size_t{1} << (input.row_variables ? (input.row_variables - 1) / 2 : 0));
    auto* second = first + (input.row_variables ? size_t(input.chunks) << (input.row_variables - 1) : 0);
    initialize<<<1, 64, 0, stream>>>(input, output, state);
    const Ext* previous = nullptr;
    for (unsigned i = 0; i < input.row_variables; ++i) {
        const unsigned remaining = input.row_variables - i - 1;
        const unsigned lo = (remaining + 1) / 2, hi = remaining / 2;
        const size_t pairs = size_t{1} << remaining, low_count = size_t{1} << lo;
        const unsigned blocks = unsigned(std::min<size_t>((pairs + threads - 1) / threads, max_blocks));
        eq_tables<<<(low_count + threads - 1) / threads, threads, 0, stream>>>(input.row_anchor + i + 1, lo, hi, low, high);
        partial<<<blocks, threads, 0, stream>>>(input, output.lane_tables, low, high, low_count, pairs, previous, parts);
        round_finish<<<1, 32, 0, stream>>>(input, output, state, parts, blocks, i);
        auto* next = i & 1 ? second : first;
        fold_rows<<<dim3(blocks, input.chunks), threads, 0, stream>>>(input, output, previous, next, pairs, i);
        previous = next;
    }
    finish<<<1, 32, 0, stream>>>(input, output, state, previous);
    return cudaPeekAtLastError();
}

} // namespace qwen_cuda
