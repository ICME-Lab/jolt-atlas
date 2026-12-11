#include "maximum.cuh"
#include "layer.cuh"
#include "proof_wire.cuh"

#include <algorithm>

namespace qwen_cuda {
namespace {
constexpr unsigned threads = 128, max_degree = 17;

unsigned log_size(unsigned n) {
    unsigned result = 0;
    for (unsigned i = n - 1; i; i >>= 1) ++result;
    return result;
}

struct Arena {
    uint8_t* data;
    size_t bytes{};
    template<class T> T* take(size_t count) {
        bytes = (bytes + alignof(T) - 1) & ~(alignof(T) - 1);
        auto* result = data ? reinterpret_cast<T*>(data + bytes) : nullptr;
        bytes += sizeof(T) * count;
        return result;
    }
};

struct Pair { Ext a, b; };
struct Scratch {
    Ext *tag, *root, *scores, *mass, *siblings, *weights, *prefix;
    Ext *factors, *folds, *inverse, *terminal, *row_final, *bit_claim, *scale;
    Pair* sums;
    Ext* bit_sums;
    ProductColumn* product_columns;
    ProductTerm* product_term;
    void* work;
};

ProductInput product(MaximumInput in, Scratch s, unsigned bits) {
    return {s.product_columns, s.product_term, 2, 1, bits, 0, in.anchor, s.root, in.transcript};
}

Scratch scratch(Arena& m, MaximumInput in, unsigned bits) {
    const size_t rows = size_t{1} << bits;
    const size_t groups = (rows + threads - 1) / threads;
    const size_t key_groups = bits > 5 ? (rows + threads / 32 - 1) / (threads / 32) : groups;
    Scratch s{m.take<Ext>(1), m.take<Ext>(1), m.take<Ext>(rows), m.take<Ext>(rows), m.take<Ext>(rows),
        m.take<Ext>(rows), m.take<Ext>(rows), m.take<Ext>(rows * bits),
        m.take<Ext>(rows * bits / 2), m.take<Ext>(bits + 2), m.take<Ext>(2), m.take<Ext>(1),
        m.take<Ext>(1), m.take<Ext>(1), m.take<Pair>(key_groups), m.take<Ext>(groups * (bits + 1)),
        m.take<ProductColumn>(2), m.take<ProductTerm>(1), nullptr};
    m.take<Ext>(0);
    s.work = m.take<uint8_t>(product_workspace_bytes(product(in, s, bits)));
    return s;
}

__device__ Ext eq(const Ext* point, unsigned bits, size_t index) {
    Ext value{1, 0};
    for (unsigned i = 0; i < bits; ++i, index >>= 1)
        value = value * (index & 1 ? point[i] : Ext{1, 0} - point[i]);
    return value;
}

__device__ Ext prefix(const Ext* point, unsigned bits, unsigned live) {
    if (live == (1u << bits)) return {1, 0};
    Ext result{}, factor{1, 0};
    for (unsigned i = bits; i; --i) {
        const Ext r = point[i - 1], l = Ext{1, 0} - r;
        if (live >> (i - 1) & 1) {
            result = result + factor * l;
            factor = factor * r;
        } else factor = factor * l;
    }
    return result;
}

__device__ Ext score(MaximumInput in, unsigned row, unsigned rank, Ext tag) {
    const int64_t value = in.scores[in.window.pairs(row) + rank];
    const uint64_t raw = uint64_t(value);
    return tag + Ext{value < 0 ? akita_cuda::sub(0, uint64_t{0} - raw) : raw, 0};
}

__device__ Ext warp(Ext v) {
    for (unsigned i = 16; i; i >>= 1)
        v = v + Ext{__shfl_xor_sync(0xffffffff, v.c0, i), __shfl_xor_sync(0xffffffff, v.c1, i)};
    return v;
}

__device__ Ext block(Ext v) {
    __shared__ Ext local[threads / 32];
    const unsigned lane = threadIdx.x & 31;
    const auto reduced = warp(v);
    if (!lane) local[threadIdx.x / 32] = reduced;
    __syncthreads();
    const Ext result = warp(lane < threads / 32 ? local[lane] : Ext{});
    __syncthreads();
    return result;
}

__device__ void absorb(akita_cuda::DuplexWarp& channel, const Ext* values, unsigned count, uint8_t* proof) {
    const unsigned lane = threadIdx.x % 32;
    for (unsigned first = 0; first < count; first += 16) {
        const unsigned take = min(count - first, 16u);
        const Ext v = lane / 2 < take ? values[first + lane / 2] : Ext{};
        channel.absorb_words(lane & 1 ? v.c1 : v.c0, 2 * take);
        if (lane < take) akita_cuda::encode_extension(proof + 16 * (first + lane), values[first + lane]);
    }
}

__device__ uint64_t inverse(uint64_t x) {
    using namespace akita_cuda;
    uint64_t result = 1;
    for (uint64_t p = modulus - 2; p; p >>= 1) {
        if (p & 1) result = reduce(wide(result, x));
        x = reduce(wide(x, x));
    }
    return result;
}

__global__ void init(MaximumInput in, MaximumOutput out, Scratch s, unsigned bits) {
    const unsigned row = blockIdx.x * threads + threadIdx.x;
    if (row >= (1u << bits)) return;
    const Ext tag = *s.tag;
    const unsigned winner = row < in.tokens ? in.winner[row] : 0;
    if (row < in.tokens && winner >= in.window.live(row)) atomicAnd(out.valid, 0u);
    s.weights[row] = eq(in.anchor, bits, row);
    s.scores[row] = row < in.tokens && winner < in.window.live(row) ? score(in, row, winner, tag) : Ext{};
    s.mass[row] = {1, 0};
    if (!row) {
        s.prefix[0] = {1, 0};
        *s.root = *in.maximum + tag * prefix(in.anchor, bits, in.tokens);
        s.product_columns[0] = {nullptr, s.scores, size_t{1} << bits};
        s.product_columns[1] = {nullptr, s.mass, size_t{1} << bits};
        *s.product_term = {nullptr, 0, 1};
        uint64_t fact = 1;
        for (unsigned i = 2; i <= bits + 1; ++i)
            fact = akita_cuda::reduce(akita_cuda::wide(fact, i));
        s.inverse[bits + 1] = {inverse(fact), 0};
        for (unsigned i = bits + 1; i; --i) s.inverse[i - 1] = s.inverse[i] * Ext{i, 0};
        *s.scale = {1, 0};
    }
}

template<bool wide>
__global__ void key_samples(MaximumInput in, Scratch s, unsigned bits, unsigned count) {
    constexpr unsigned lanes = wide ? 32 : 1;
    const unsigned lane = threadIdx.x % lanes;
    const unsigned row = blockIdx.x * (threads / lanes) + threadIdx.x / lanes;
    const unsigned key = row < in.tokens ? in.winner[row] : 0;
    const unsigned first = ((key >> bits) ^ 1u) << bits;
    Ext sibling{};
    if (row < in.tokens && first < in.window.live(row)) {
        const unsigned span = min(1u << bits, in.window.live(row) - first);
        const Ext tag = *s.tag;
        for (unsigned i = lane; i < span; i += lanes)
            sibling = sibling + s.prefix[i] * score(in, row, first + i, tag);
    }
    if constexpr (wide) sibling = warp(sibling);
    Pair value{};
    if (row < count && !lane) {
        s.siblings[row] = sibling;
        const Ext w = s.weights[row] * s.mass[row], selected = s.scores[row];
        if (!(key >> bits & 1)) value = {w * selected, w * (selected - sibling - sibling)};
        else value = {{}, Ext{2, 0} * w * (selected + selected - sibling)};
    }
    const Ext a = block(value.a), b = block(value.b);
    if (!threadIdx.x) s.sums[blockIdx.x] = {a, b};
}

__global__ void key_message(MaximumInput in, MaximumOutput out, Scratch s, unsigned round, unsigned blocks) {
    Pair sum{};
    for (unsigned i = threadIdx.x; i < blocks; i += 32) {
        sum.a = sum.a + s.sums[i].a;
        sum.b = sum.b + s.sums[i].b;
    }
    const Ext values[]{warp(sum.a), warp(sum.b)};
    akita_cuda::DuplexWarp channel(*in.transcript);
    absorb(channel, values, 2, out.proof + 32 * round);
    Ext r{};
    const bool ok = channel.challenge(r);
    if (!threadIdx.x) {
        const Ext g1 = *s.root - values[0], first = g1 - values[0], second = values[1] - g1 - first;
        *s.root = values[0] + r * (first + (r - Ext{1, 0}) * s.inverse[2] * second);
        out.key_point[round] = r;
        if (!ok) atomicAnd(out.valid, 0u);
    }
    channel.store(*in.transcript);
}

__global__ void bind_key(MaximumInput in, MaximumOutput out, Scratch s, unsigned round, unsigned count,
                         unsigned next_prefix_count) {
    const unsigned row = blockIdx.x * threads + threadIdx.x;
    if (row >= count) return;
    const unsigned key = row < in.tokens ? in.winner[row] : 0;
    const Ext r = out.key_point[round], keep = key >> round & 1 ? r : Ext{1, 0} - r;
    s.scores[row] = akita_cuda::fold(s.siblings[row], s.scores[row], keep);
    s.mass[row] = s.mass[row] * keep;
    // This kernel owns one row and the corresponding next-prefix entry.
    if (row < next_prefix_count) s.prefix[row] = eq(out.key_point, round + 1, row);
}

__global__ void prepare_bits(MaximumInput in, MaximumOutput out, Scratch s, unsigned bits) {
    const unsigned n = 1u << bits, i = blockIdx.x * threads + threadIdx.x;
    if (i < n) {
        const unsigned key = i < in.tokens ? in.winner[i] : 0;
        for (unsigned j = 0; j < bits; ++j)
            s.factors[size_t(j) * n + i] = Ext{(key >> j) & 1u, 0};
    }
    if (!i) {
        *s.bit_claim = s.terminal[1];
        Ext scale{1, 0};
        for (unsigned j = 0; j < bits; ++j) {
            const Ext t = in.anchor[j];
            scale = scale * akita_cuda::fold(Ext{1, 0} - t, t, out.row_point[j]);
        }
        const Ext expected = scale * s.terminal[0] * s.terminal[1];
        if (expected.c0 != s.row_final->c0 || expected.c1 != s.row_final->c1)
            atomicAnd(out.valid, 0u);
        if (!bits) *out.score = s.terminal[0] - *s.tag;
    }
}

__global__ void bit_samples(MaximumOutput out, Scratch s, const Ext* data,
                            unsigned bits, unsigned round, unsigned pairs) {
    const unsigned i = blockIdx.x * threads + threadIdx.x;
    Ext factors[max_degree]{};
    if (i < pairs) {
        const Ext weight = eq(out.row_point + round + 1, bits - round - 1, i);
        for (unsigned sample = 0; sample <= bits; ++sample) {
            const Ext t{sample ? sample + 1 : 0, 0};
            Ext v = weight;
            for (unsigned j = 0; j < bits; ++j) {
                const auto* col = data + size_t(j) * pairs * 2 + i * 2;
                const Ext k = out.key_point[j], base = Ext{1, 0} - k;
                v = v * akita_cuda::fold(base, k, akita_cuda::fold(col[0], col[1], t));
            }
            factors[sample] = v;
        }
    }
    for (unsigned j = 0; j <= bits; ++j) {
        const Ext value = block(factors[j]);
        if (!threadIdx.x) s.bit_sums[size_t(blockIdx.x) * (bits + 1) + j] = value;
    }
}

__device__ uint8_t* bit_proof(MaximumOutput out, unsigned bits, unsigned round) {
    return out.proof + 80 * bits + 32 + size_t(round) * (bits + 1) * 16;
}

__global__ void bit_message(MaximumInput in, MaximumOutput out, Scratch s, unsigned bits,
                            unsigned round, unsigned blocks) {
    const unsigned lane = threadIdx.x, degree = bits + 1;
    Ext values[max_degree]{};
    const Ext target = out.row_point[round], left = Ext{1, 0} - target, scale = *s.scale;
    const unsigned first = lane < degree ? lane : 0;
    Ext subtotal{};
    for (unsigned i = 0; i < blocks; ++i) subtotal = subtotal + s.bit_sums[size_t(i) * degree + first];
    subtotal = subtotal * scale * akita_cuda::fold(left, target, Ext{first ? first + 1 : 0, 0});
    for (unsigned i = 0; i < degree; ++i) {
        values[i] = {__shfl_sync(0xffffffff, subtotal.c0, i), __shfl_sync(0xffffffff, subtotal.c1, i)};
    }
    akita_cuda::DuplexWarp channel(*in.transcript);
    absorb(channel, values, degree, bit_proof(out, bits, round));
    Ext r{};
    const bool ok = channel.challenge(r);
    if (!lane) {
        Ext diff[max_degree + 1]{values[0], *s.bit_claim - values[0]};
        for (unsigned i = 1; i < degree; ++i) diff[i + 1] = values[i];
        Ext claim = diff[0], power{1, 0};
        for (unsigned i = 1; i <= degree; ++i) {
            power = power * (r - Ext{i - 1, 0});
            for (unsigned j = 0; j + i <= degree; ++j) diff[j] = diff[j + 1] - diff[j];
            claim = claim + diff[0] * power * s.inverse[i];
        }
        *s.bit_claim = claim;
        *s.scale = scale * akita_cuda::fold(left, target, r);
        out.bit_point[round] = r;
        if (!ok) atomicAnd(out.valid, 0u);
    }
    channel.store(*in.transcript);
}

__global__ void fold_bits(MaximumOutput out, const Ext* from, Ext* to, unsigned bits, unsigned round, unsigned pairs) {
    const unsigned i = blockIdx.x * threads + threadIdx.x, col = blockIdx.y;
    if (i >= pairs) return;
    const auto* src = from + size_t(col) * pairs * 2 + i * 2;
    to[size_t(col) * pairs + i] = akita_cuda::fold(src[0], src[1], out.bit_point[round]);
}

__global__ void finish(MaximumInput in, MaximumOutput out, Scratch s, const Ext* factors, unsigned bits) {
    if (threadIdx.x < bits) out.winner_bits[threadIdx.x] = factors[threadIdx.x];
    akita_cuda::DuplexWarp channel(*in.transcript);
    absorb(channel, factors, bits, bit_proof(out, bits, bits));
    channel.store(*in.transcript);
    Ext live{};
    for (unsigned i = threadIdx.x; i < in.tokens; i += 32)
        live = live + prefix(out.key_point, bits, in.window.live(i)) * eq(out.row_point, bits, i);
    live = warp(live);
    if (!threadIdx.x) {
        Ext expected = *s.scale;
        for (unsigned i = 0; i < bits; ++i) {
            const Ext k = out.key_point[i];
            expected = expected * akita_cuda::fold(Ext{1, 0} - k, k, factors[i]);
        }
        *out.score = s.terminal[0] - *s.tag * live;
        if (expected.c0 != s.bit_claim->c0 || expected.c1 != s.bit_claim->c1) atomicAnd(out.valid, 0u);
    }
}

bool supported(MaximumInput in) { return in.tokens && in.tokens <= 65535; }

} // namespace

size_t maximum_workspace_bytes(MaximumInput in) {
    if (!supported(in)) return 0;
    Arena a{nullptr};
    scratch(a, in, log_size(in.tokens));
    return a.bytes;
}

size_t maximum_proof_bytes(MaximumInput in) {
    if (!supported(in)) return 0;
    const unsigned bits = log_size(in.tokens);
    return 80 * bits + 32 + (bits * (bits + 1) + bits) * 16;
}

cudaError_t record_maximum(MaximumInput in, MaximumOutput out, void* workspace,
                           size_t bytes, cudaStream_t stream) {
    const size_t need = maximum_workspace_bytes(in);
    const unsigned bits = need ? log_size(in.tokens) : 0;
    if (!need || !workspace || bytes < need || uintptr_t(workspace) % alignof(Ext) ||
        !in.scores || !in.winner || !in.maximum || !in.transcript || !out.proof || !out.score || !out.valid ||
        (bits && (!in.anchor || !out.key_point || !out.row_point || !out.bit_point || !out.winner_bits)))
        return cudaErrorInvalidValue;
    Arena a{static_cast<uint8_t*>(workspace)};
    const auto s = scratch(a, in, bits);
    auto status = record_challenges({in.transcript, s.tag, 1, out.valid}, stream);
    if (status != cudaSuccess) return status;
    const unsigned rows = 1u << bits, blocks = (rows + threads - 1) / threads;
    // Initialization writes one element per padded row.
    init<<<blocks, threads, 0, stream>>>(in, out, s, bits);
    for (unsigned round = 0; round < bits; ++round) {
        const unsigned key_blocks = round < 5 ? blocks : (rows + threads / 32 - 1) / (threads / 32);
        if (round < 5) key_samples<false><<<key_blocks, threads, 0, stream>>>(in, s, round, rows);
        else key_samples<true><<<key_blocks, threads, 0, stream>>>(in, s, round, rows);
        key_message<<<1, 32, 0, stream>>>(in, out, s, round, key_blocks);
        const unsigned next_prefix_count = round + 1 < bits ? 1u << (round + 1) : 0;
        bind_key<<<blocks, threads, 0, stream>>>(in, out, s, round, rows, next_prefix_count);
    }
    const auto p = product(in, s, bits);
    status = record_product(p, {out.proof + 32 * bits, out.row_point, s.terminal, out.valid, s.row_final},
                            s.work, product_workspace_bytes(p), stream);
    if (status != cudaSuccess) return status;
    prepare_bits<<<blocks, threads, 0, stream>>>(in, out, s, bits);
    if (!bits) return cudaPeekAtLastError();
    Ext* values = s.factors;
    for (unsigned round = 0; round < bits; ++round) {
        const unsigned pairs = rows >> (round + 1), count = (pairs + threads - 1) / threads;
        bit_samples<<<count, threads, 0, stream>>>(out, s, values, bits, round, pairs);
        bit_message<<<1, 32, 0, stream>>>(in, out, s, bits, round, count);
        Ext* next = round & 1 ? s.factors : s.folds;
        fold_bits<<<dim3(count, bits), threads, 0, stream>>>(out, values, next, bits, round, pairs);
        values = next;
    }
    finish<<<1, 32, 0, stream>>>(in, out, s, values, bits);
    return cudaPeekAtLastError();
}

} // namespace qwen_cuda
