#include "lookup.cuh"

#include "proof_wire.cuh"
#include <algorithm>

namespace qwen_cuda {
namespace {

using akita_cuda::fold;
constexpr unsigned threads = 128, max_blocks = 4096, tail_bits = 8;
constexpr unsigned histogram_stripes = 16;

struct Samples { Ext v[6]; };

struct Memory {
    Ext *stripes, *bins, *table, *first, *second, *low, *high;
    Ext *root, *address_final, *point_final, *scale;
    ProductColumn* columns;
    ProductTerm* term;
    Samples* partial;
    void* address_work;
};

struct Arena {
    uint8_t* data;
    size_t bytes{};

    template<class T> T* take(size_t n) {
        bytes = (bytes + alignof(T) - 1) & ~(alignof(T) - 1);
        auto* p = data ? reinterpret_cast<T*>(data + bytes) : nullptr;
        bytes += sizeof(T) * n;
        return p;
    }
};

__host__ __device__ unsigned address_chunks(LookupInput in) {
    return in.quotient_lookup ? 2 : in.chunks;
}

bool supported(LookupInput in) {
    const bool table = in.quotient_lookup
        ? in.chunks >= 2 && in.chunks <= 5 && in.entries == 64 && !in.gamma
        : in.chunks && in.chunks <= 4 && in.entries >= 2 && in.entries <= (1u << (4 * in.chunks)) &&
          (in.chunks == 1 || in.entries > (1u << (4 * (in.chunks - 1))));
    return table && in.row_variables <= 30 &&
        in.live && in.live <= (size_t{1} << in.row_variables) &&
        (!in.row_variables || in.live > (size_t{1} << (in.row_variables - 1)));
}

ProductInput address_job(LookupInput in, Memory m) {
    const unsigned bits = address_chunks(in) * 4;
    return {m.columns, m.term, 2, 1, bits, bits, nullptr, m.root, in.transcript};
}

__host__ __device__ size_t live_pairs(LookupInput in, unsigned round) {
    return 1 + ((in.live - 1) >> (round + 1));
}

Memory layout(Arena& a, LookupInput in) {
    const size_t entries = size_t{1} << (4 * address_chunks(in));
    Memory m{};
    m.stripes = a.take<Ext>(entries * histogram_stripes);
    m.bins = a.take<Ext>(entries);
    m.table = a.take<Ext>(entries);
    m.low = a.take<Ext>(size_t{1} << ((in.row_variables + 1) / 2));
    m.high = a.take<Ext>(size_t{1} << (in.row_variables / 2));
    m.root = a.take<Ext>(1);
    m.address_final = a.take<Ext>(2);
    m.point_final = a.take<Ext>(1);
    m.scale = a.take<Ext>(1);
    m.columns = a.take<ProductColumn>(2);
    m.term = a.take<ProductTerm>(1);
    m.partial = a.take<Samples>(max_blocks);
    // Address reduction and row folding use the same arena tail.
    const size_t checkpoint = a.bytes;
    a.take<Ext>(0);
    m.address_work = a.take<uint8_t>(product_workspace_bytes(address_job(in, m)));
    const size_t end = a.bytes;
    a.bytes = checkpoint;
    m.first = a.take<Ext>(in.row_variables > tail_bits + 1 ? 2 * live_pairs(in, 1) * in.chunks : 0);
    m.second = a.take<Ext>(in.row_variables > tail_bits + 2 ? 2 * live_pairs(in, 2) * in.chunks : 0);
    a.bytes = std::max(a.bytes, end);
    return m;
}

__device__ constexpr Ext one() { return {1, 0}; }

__device__ Ext eq(const Ext* point, unsigned bits, size_t row) {
    Ext value = one();
    for (unsigned i = 0; i < bits; ++i, row >>= 1)
        value = value * (row & 1 ? point[i] : one() - point[i]);
    return value;
}

__device__ Ext live_weight(const Ext* point, unsigned bits, size_t live) {
    if (live == (size_t{1} << bits)) return one();
    Ext weight{}, leading = one();
    for (unsigned i = bits; i > 0; --i) {
        const Ext x = point[i - 1];
        if (live & (size_t{1} << (i - 1))) {
            weight = weight + leading * (one() - x);
            leading = leading * x;
        } else leading = leading * (one() - x);
    }
    return weight;
}

__global__ void make_tables(LookupInput in, Memory m, unsigned skip) {
    const unsigned bits = in.row_variables - skip, low = (bits + 1) / 2;
    const size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    const auto* anchor = skip ? in.anchor + skip : in.anchor;
    if (i < (size_t{1} << low)) m.low[i] = eq(anchor, low, i);
    if (i < (size_t{1} << (bits - low))) m.high[i] = eq(low ? anchor + low : anchor, bits - low, i);
}

__device__ Ext weight(Memory m, unsigned bits, size_t i) {
    const unsigned low = (bits + 1) / 2;
    return m.low[i & ((size_t{1} << low) - 1)] * m.high[i >> low];
}

__device__ Ext warp_sum(Ext x) {
    for (unsigned i = 16; i; i /= 2)
        x = x + Ext{__shfl_xor_sync(0xffffffff, x.c0, i), __shfl_xor_sync(0xffffffff, x.c1, i)};
    return x;
}

__device__ void atomic_field(uint64_t* ptr, uint64_t val) {
    if (!val) return;
    auto* u = reinterpret_cast<unsigned long long*>(ptr);
    auto old = atomicAdd(u, 0ULL);
    for (;;) {
        const auto next = atomicCAS(u, old, akita_cuda::add(old, val));
        if (old == next) return;
        old = next;
    }
}

__device__ Ext peers(Ext sum, unsigned mask) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned rank = __popc(mask & ((1u << lane) - 1)), count = __popc(mask);
    for (unsigned step = 1; step < count; step *= 2) {
        const unsigned other = rank + step < count ? rank + step : rank;
        unsigned src;
        asm("fns.b32 %0, %1, 0, %2;" : "=r"(src) : "r"(mask), "r"(other + 1));
        const Ext a{__shfl_sync(mask, sum.c0, src), __shfl_sync(mask, sum.c1, src)};
        if (other != rank) sum = sum + a;
    }
    return sum;
}

template<unsigned chunks>
__global__ void histogram(LookupInput in, LookupOutput out, Memory m, unsigned count) {
    const size_t stripe = (blockIdx.x % histogram_stripes) * size_t(count);
    const unsigned lane = threadIdx.x % 32;
    for (size_t base = blockIdx.x * size_t(blockDim.x); base < in.live; base += gridDim.x * size_t(blockDim.x)) {
        const size_t i = base + threadIdx.x;
        unsigned key = 0;
        bool valid = i < in.live;
        if (valid) for (unsigned j = 0; j < chunks; ++j) {
            const unsigned x = in.digit[j][i];
            valid &= x < 16;
            key |= (x & 15) << (4 * j);
        }
        if (!in.quotient_lookup) valid &= key < in.entries;
        if (!valid && i < in.live) atomicAnd(out.valid, 0u);
        valid &= key < count;
        const unsigned mask = __match_any_sync(0xffffffff, valid ? key : count);
        if (valid) {
            const Ext sum = peers(weight(m, in.row_variables, i), mask);
            if (unsigned(__ffs(mask) - 1) == lane) {
                auto* bin = m.stripes + stripe + key;
                atomic_field(&bin->c0, sum.c0);
                atomic_field(&bin->c1, sum.c1);
            }
        }
    }
}

__global__ void init(LookupInput in, Memory m, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Ext value = i < in.entries ? akita_cuda::signed_digit(in.table[i]) :
        in.quotient_lookup ? Ext{} : *in.range_tag;
    if (in.gamma) value = value + *in.gamma * Ext{i, 0};
    m.table[i] = value;
    Ext bin{};
    for (unsigned stripe = 0; stripe < histogram_stripes; ++stripe)
        bin = bin + m.stripes[size_t(stripe) * count + i];
    if (!i) {
        const Ext padding = one() - live_weight(in.anchor, in.row_variables, in.live);
        bin = bin + padding;
        *m.root = *in.claim + padding * value;
        *m.scale = one();
        m.columns[0] = {nullptr, m.bins, count};
        m.columns[1] = {nullptr, m.table, count};
        *m.term = {nullptr, 0, 1};
    }
    m.bins[i] = bin;
}

__global__ void lane_weights(LookupInput in, LookupOutput out) {
    const unsigned i = threadIdx.x;
    if (i < 16 * in.chunks) {
        out.lanes[i] = i / 16 < address_chunks(in)
            ? eq(out.address_point + (i / 16) * 4, 4, i % 16) : Ext{uint64_t(i % 16 == 0), 0};
    }
}

__device__ Ext source(LookupInput in, LookupOutput out, unsigned chunk, size_t row) {
    const unsigned key = row < in.live ? in.digit[chunk][row] : 0;
    return out.lanes[chunk * 16 + (key & 15)];
}

__device__ Samples add(Samples a, Samples b, unsigned degree) {
    for (unsigned i = 0; i < degree; ++i) a.v[i] = a.v[i] + b.v[i];
    return a;
}

__device__ Samples warp(Samples a, unsigned degree) {
    for (unsigned i = 0; i < degree; ++i) a.v[i] = warp_sum(a.v[i]);
    return a;
}

__device__ Samples block_reduce(Samples a, unsigned degree) {
    __shared__ Samples sums[threads / 32];
    const unsigned lane = threadIdx.x % 32;
    a = warp(a, degree);
    if (!lane) sums[threadIdx.x / 32] = a;
    __syncthreads();
    return warp(lane < threads / 32 ? sums[lane] : Samples{}, degree);
}

struct Pair { Ext l, r; };

__device__ Pair pair(LookupInput in, LookupOutput out, unsigned c, const Ext* previous,
                     unsigned round, size_t i, Ext challenge) {
    if (!round) return {source(in, out, c, 2 * i), source(in, out, c, 2 * i + 1)};
    if (previous) {
        const size_t stride = 2 * live_pairs(in, round - 1);
        const auto* p = previous + size_t(c) * stride + 4 * i;
        return {fold(p[0], p[1], challenge),
                4 * i + 2 < stride ? fold(p[2], p[3], challenge) : out.lanes[c * 16]};
    }
    return {fold(source(in, out, c, 4 * i), source(in, out, c, 4 * i + 1), challenge),
            fold(source(in, out, c, 4 * i + 2), source(in, out, c, 4 * i + 3), challenge)};
}

template<unsigned chunks>
__device__ Samples evaluate_pairs(const Pair* pairs, Ext w) {
    Samples s{};
    for (unsigned j = 0; j <= chunks; ++j) {
        const Ext x{j ? j + 1 : 0, 0};
        Ext v = w;
        for (unsigned c = 0; c < chunks; ++c) v = v * fold(pairs[c].l, pairs[c].r, x);
        s.v[j] = v;
    }
    return s;
}

template<unsigned chunks>
__global__ void row_samples(LookupInput in, LookupOutput out, Memory m, const Ext* previous,
                            Ext* current, unsigned round, size_t pairs) {
    const unsigned degree = chunks + 1;
    const Ext r = round ? out.row_point[round - 1] : Ext{};
    Samples sum{};
    for (size_t i = size_t(blockIdx.x) * threads + threadIdx.x; i < pairs; i += size_t(gridDim.x) * threads) {
        Pair values[chunks];
        for (unsigned c = 0; c < chunks; ++c) {
            values[c] = pair(in, out, c, previous, round, i, r);
            if (current) {
                current[size_t(c) * pairs * 2 + 2 * i] = values[c].l;
                current[size_t(c) * pairs * 2 + 2 * i + 1] = values[c].r;
            }
        }
        sum = add(sum, evaluate_pairs<chunks>(values, weight(m, in.row_variables - round - 1, i)), degree);
    }
    const auto total = block_reduce(sum, degree);
    if (!threadIdx.x) m.partial[blockIdx.x] = total;
}

__device__ void absorb(akita_cuda::DuplexWarp& channel, const Ext* values, unsigned count, uint8_t* proof) {
    const unsigned lane = threadIdx.x % 32;
    const Ext v = lane / 2 < count ? values[lane / 2] : Ext{};
    channel.absorb_words(lane & 1 ? v.c1 : v.c0, 2 * count);
    if (lane < count) akita_cuda::encode_extension(proof + 16 * lane, values[lane]);
}

__device__ uint8_t* row_proof(LookupInput in, LookupOutput out, unsigned round) {
    return out.proof + size_t(address_chunks(in)) * 4 * 32 + size_t(round) * (in.chunks + 1) * 16;
}

__device__ Ext bind(LookupInput in, LookupOutput out, Memory m, akita_cuda::DuplexWarp& channel,
                    Samples sum, unsigned round) {
    const unsigned degree = in.chunks + 1;
    const Ext a = in.anchor[round], b = one() - a;
    const Ext prefix = *m.scale * m.address_final[1];
    for (unsigned i = 0; i < degree; ++i)
        sum.v[i] = sum.v[i] * prefix * fold(b, a, Ext{i ? i + 1 : 0, 0});
    absorb(channel, sum.v, degree, row_proof(in, out, round));
    Ext r{};
    const bool valid = channel.challenge(r);
    if (!(threadIdx.x % 32)) {
        const uint64_t inv[]{1, 1, 9223372036854775779ULL, 3074457345618258593ULL,
                             14603672391686728316ULL, 10299432107821166286ULL, 1716572017970194381ULL};
        Ext differences[7]{sum.v[0], *m.point_final - sum.v[0]};
        for (unsigned i = 1; i < degree; ++i) differences[i + 1] = sum.v[i];
        Ext coefficient = one(), claim = differences[0];
        for (unsigned i = 1; i <= degree; ++i) {
            coefficient = coefficient * (r - Ext{i - 1, 0});
            for (unsigned j = 0; j + i <= degree; ++j)
                differences[j] = differences[j + 1] - differences[j];
            claim = claim + coefficient * Ext{inv[i], 0} * differences[0];
        }
        *m.point_final = claim;
        *m.scale = *m.scale * fold(b, a, r);
        out.row_point[round] = r;
        if (!valid) atomicAnd(out.valid, 0u);
    }
    return r;
}

__global__ void row_message(LookupInput in, LookupOutput out, Memory m, unsigned round, unsigned count) {
    Samples acc{};
    for (unsigned i = threadIdx.x; i < count; i += 32) acc = add(acc, m.partial[i], in.chunks + 1);
    if (!threadIdx.x) {
        // The omitted suffix has key zero at every fold. Its row-equality
        // weights sum to one minus the active pair prefix's weight.
        const unsigned remaining = in.row_variables - round - 1;
        Ext padding = one() - live_weight(in.anchor + round + 1, remaining, live_pairs(in, round));
        for (unsigned c = 0; c < in.chunks; ++c) padding = padding * out.lanes[c * 16];
        for (unsigned i = 0; i <= in.chunks; ++i) acc.v[i] = acc.v[i] + padding;
    }
    akita_cuda::DuplexWarp channel(*in.transcript);
    bind(in, out, m, channel, warp(acc, in.chunks + 1), round);
    channel.store(*in.transcript);
}

template<unsigned chunks>
__global__ void tail(LookupInput in, LookupOutput out, Memory m, unsigned start, const Ext* previous) {
    __shared__ Ext data[2][chunks][1u << tail_bits], next;
    const unsigned thread = threadIdx.x;
    const unsigned n = 1u << (in.row_variables - start);
    const Ext prior = start ? out.row_point[start - 1] : Ext{};
    for (unsigned i = thread; i < chunks * n; i += threads) {
        const unsigned c = i / n, row = i % n;
        if (!start) data[0][c][row] = source(in, out, c, row);
        else if (previous) {
            const size_t stride = 2 * live_pairs(in, start - 1);
            const auto* column = previous + c * stride;
            data[0][c][row] = 2 * row < stride
                ? fold(column[2 * row], column[2 * row + 1], prior) : out.lanes[c * 16];
        }
        else data[0][c][row] = fold(source(in, out, c, 2 * row), source(in, out, c, 2 * row + 1), prior);
    }
    __syncthreads();
    akita_cuda::DuplexWarp channel(*in.transcript);
    unsigned side = 0;
    for (unsigned round = start; round < in.row_variables; ++round) {
        const unsigned bits = in.row_variables - round - 1, pairs = 1u << bits;
        Samples acc{};
        for (unsigned i = thread; i < pairs; i += threads) {
            Pair p[chunks];
            for (unsigned c = 0; c < chunks; ++c)
                p[c] = {data[side][c][2 * i], data[side][c][2 * i + 1]};
            acc = add(acc, evaluate_pairs<chunks>(p, eq(in.anchor + round + 1, bits, i)), chunks + 1);
        }
        const Samples total = block_reduce(acc, chunks + 1);
        if (thread < 32) {
            const Ext r = bind(in, out, m, channel, total, round);
            if (!thread) next = r;
        }
        __syncthreads();
        for (unsigned i = thread; i < chunks * pairs; i += threads) {
            const unsigned c = i / pairs, j = i % pairs;
            data[side ^ 1][c][j] = fold(data[side][c][2 * j], data[side][c][2 * j + 1], next);
        }
        __syncthreads();
        side ^= 1;
    }
    if (thread < 32) {
        Ext terminal[chunks];
        for (unsigned c = 0; c < chunks; ++c) terminal[c] = data[side][c][0];
        absorb(channel, terminal, chunks, row_proof(in, out, in.row_variables));
        channel.store(*in.transcript);
        if (thread < chunks) {
            const Ext padding = one() - live_weight(out.row_point, in.row_variables, in.live);
            out.value[thread] = terminal[thread] - padding * out.lanes[thread * 16];
        }
        if (!thread) {
            Ext expected = *m.scale * m.address_final[1];
            for (unsigned c = 0; c < chunks; ++c) expected = expected * terminal[c];
            if (expected.c0 != m.point_final->c0 || expected.c1 != m.point_final->c1) atomicAnd(out.valid, 0u);
        }
    }
}

unsigned grid(size_t count) { return unsigned(std::min<size_t>((count + threads - 1) / threads, max_blocks)); }

template<unsigned chunks>
cudaError_t record(LookupInput in, LookupOutput out, Memory m, cudaStream_t stream) {
    const unsigned count = 1u << (4 * address_chunks(in));
    const auto cleared = cudaMemsetAsync(m.stripes, 0, size_t(count) * histogram_stripes * sizeof(Ext), stream);
    if (cleared != cudaSuccess) return cleared;
    const auto weights = [&](unsigned skip) {
        const unsigned low = (in.row_variables - skip + 1) / 2;
        make_tables<<<((1u << low) + threads - 1) / threads, threads, 0, stream>>>(in, m, skip);
    };
    weights(0);
    histogram<chunks><<<grid(in.live), threads, 0, stream>>>(in, out, m, count);
    init<<<grid(count), threads, 0, stream>>>(in, m, count);
    const auto address = address_job(in, m);
    const auto result = record_product(address,
        {out.proof, out.address_point, m.address_final, out.valid, m.point_final, true},
        m.address_work, product_workspace_bytes(address), stream);
    if (result != cudaSuccess) return result;
    lane_weights<<<1, 96, 0, stream>>>(in, out);
    const unsigned start = in.row_variables > tail_bits ? in.row_variables - tail_bits : 0;
    const Ext* previous = nullptr;
    for (unsigned round = 0; round < start; ++round) {
        weights(round + 1);
        const size_t pairs = live_pairs(in, round);
        const unsigned blocks = grid(pairs);
        Ext* current = !round ? nullptr : round & 1 ? m.first : m.second;
        row_samples<chunks><<<blocks, threads, 0, stream>>>(in, out, m, previous, current, round, pairs);
        row_message<<<1, 32, 0, stream>>>(in, out, m, round, blocks);
        previous = current;
    }
    tail<chunks><<<1, threads, 0, stream>>>(in, out, m, start, previous);
    return cudaPeekAtLastError();
}

} // namespace

size_t lookup_workspace_bytes(LookupInput in) {
    if (!supported(in)) return 0;
    Arena a{nullptr};
    layout(a, in);
    return a.bytes;
}

size_t lookup_proof_bytes(LookupInput in) {
    return supported(in) ? size_t(address_chunks(in)) * 128 + size_t(in.row_variables) * (in.chunks + 1) * 16 + 16 * in.chunks : 0;
}

cudaError_t record_lookup(LookupInput in, LookupOutput out, void* memory, size_t bytes, cudaStream_t stream) {
    const auto need = lookup_workspace_bytes(in);
    if (!need || !memory || bytes < need || uintptr_t(memory) % alignof(Ext) || !in.table ||
        (in.row_variables && !in.anchor) || !in.claim || !in.range_tag || !in.transcript ||
        !out.proof || !out.address_point || (in.row_variables && !out.row_point) ||
        !out.lanes || !out.value || !out.valid) return cudaErrorInvalidValue;
    for (unsigned i = 0; i < in.chunks; ++i) if (!in.digit[i]) return cudaErrorInvalidValue;
    Arena arena{static_cast<uint8_t*>(memory)};
    const auto m = layout(arena, in);
    switch (in.chunks) {
    case 1: return record<1>(in, out, m, stream);
    case 2: return record<2>(in, out, m, stream);
    case 3: return record<3>(in, out, m, stream);
    case 4: return record<4>(in, out, m, stream);
    case 5: return record<5>(in, out, m, stream);
    default: return cudaErrorInvalidValue;
    }
}

} // namespace qwen_cuda
