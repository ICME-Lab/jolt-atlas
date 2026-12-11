#include "product.cuh"
#include "proof_wire.cuh"
#include "operand.cuh"

#include <algorithm>

namespace qwen_cuda {
namespace {

constexpr unsigned threads = 128, blocks_max = 2048;
constexpr unsigned tail_bytes = 24 * 1024;

struct RoundCoefficients { Ext first, leading, last, at_two; };
struct Round {
    Ext claim, scale, left, right, reciprocal;
};
struct Scratch {
    RoundCoefficients* partial;
    Round* round;
    Ext *low, *high, *first, *second, *mixed;
};

__device__ constexpr Ext one() { return {1, 0}; }

bool supported(ProductInput in) {
    if (!in.column_count || !in.term_count || in.variables > 30 ||
        in.unweighted > in.variables) return false;
    const uint64_t rows = uint64_t{1} << in.variables;
    return uint64_t(in.column_count) <= SIZE_MAX / 3 / sizeof(Ext) / rows;
}

struct Arena {
    uint8_t* base;
    size_t size{};

    template<class T> T* take(size_t count) {
        size = (size + alignof(T) - 1) & ~(size_t(alignof(T)) - 1);
        auto* ptr = base ? reinterpret_cast<T*>(base + size) : nullptr;
        size += count * sizeof(T);
        return ptr;
    }
};

Scratch scratch(Arena& arena, ProductInput in, unsigned active_variables) {
    const size_t width = size_t{1} << active_variables;
    const unsigned weight_bits = in.variables - in.unweighted;
    return {arena.take<RoundCoefficients>(blocks_max), arena.take<Round>(1),
        arena.take<Ext>(size_t{1} << ((weight_bits + 1) / 2)),
        arena.take<Ext>(size_t{1} << (weight_bits / 2)),
        arena.take<Ext>((width / 2) * in.column_count),
        arena.take<Ext>((width / 4) * in.column_count),
        in.mixing ? arena.take<Ext>(in.term_count) : nullptr};
}


__global__ void mix_terms(ProductInput in, Ext* mixed) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < in.term_count) {
        const auto term = in.terms[i];
        mixed[i] = in.mixing[term.equation] * (term.coefficient ? *term.coefficient : one());
    }
}

__device__ Ext eq(const Ext* anchor, unsigned bits, size_t i) {
    Ext out = one();
    for (unsigned j = 0; j < bits; ++j, i >>= 1)
        out = out * (i & 1 ? anchor[j] : one() - anchor[j]);
    return out;
}

__device__ Ext inverse(Ext z) {
    using namespace akita_cuda;
    const uint64_t b2 = square(Ext{z.c1, 0}).c0;
    uint64_t base = sub(square(Ext{z.c0, 0}).c0, add(b2, b2)), v = 1;
    for (uint64_t n = modulus - 2; n; n >>= 1) {
        if (n & 1) v = reduce(wide(v, base));
        base = reduce(wide(base, base));
    }
    return {reduce(wide(v, z.c0)), sub(0, reduce(wide(v, z.c1)))};
}

__device__ bool zero(Ext x) { return !(x.c0 | x.c1); }

__global__ void init(ProductInput in, Scratch s) {
    *s.round = {*in.claim, one(), one(), one(), one()};
}

__global__ void make_weights(ProductInput in, Scratch s, unsigned round, unsigned bits, bool weighted) {
    const size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    const unsigned consumed = round < in.unweighted ? 0 : round - in.unweighted;
    const unsigned low = (bits + 1) / 2;
    const Ext* anchor = in.anchor;
    if (consumed || weighted) anchor += consumed + unsigned(weighted);
    if (i < (size_t{1} << low)) s.low[i] = eq(anchor, low, i);
    if (i < (size_t{1} << (bits - low))) s.high[i] = eq(low ? anchor + low : anchor, bits - low, i);
    if (!i) {
        const Ext a = weighted ? in.anchor[consumed] : one();
        const Ext right = weighted ? s.round->scale * a : one();
        s.round->right = right;
        s.round->left = weighted ? s.round->scale - right : one();
        s.round->reciprocal = !weighted ? one() : zero(right) ? Ext{} : inverse(right);
    }
}

struct Products {
    akita_cuda::DotProduct a, b;
    __device__ void add(Ext x, Ext y) {
        a.accumulate(x.c0, y.c0);
        a.accumulate(akita_cuda::add(x.c1, x.c1), y.c1);
        b.accumulate(x.c0, y.c1);
        b.accumulate(x.c1, y.c0);
    }
    __device__ Ext value() const { return {a.value(), b.value()}; }
};

__device__ RoundCoefficients plus(RoundCoefficients a, RoundCoefficients b) {
    return {a.first + b.first, a.leading + b.leading, a.last + b.last, a.at_two + b.at_two};
}

__device__ Ext warp(Ext value) {
    for (unsigned step = 16; step; step >>= 1)
        value = value + Ext{__shfl_xor_sync(0xffffffff, value.c0, step),
                            __shfl_xor_sync(0xffffffff, value.c1, step)};
    return value;
}

__device__ RoundCoefficients warp(RoundCoefficients a) { return {warp(a.first), warp(a.leading), warp(a.last), warp(a.at_two)}; }

__device__ RoundCoefficients block(RoundCoefficients a) {
    __shared__ RoundCoefficients partials[threads / 32];
    const unsigned lane = threadIdx.x & 31;
    a = warp(a);
    if (!lane) partials[threadIdx.x / 32] = a;
    __syncthreads();
    return warp(lane < threads / 32 ? partials[lane] : RoundCoefficients{});
}

struct Pair { Ext a, b; };

__device__ Pair load(ProductInput in, const Ext* previous, unsigned column, size_t pair,
                     size_t pairs, unsigned round, Ext r) {
    using akita_cuda::fold;
    if (!round) {
        const auto source = in.columns[column];
        return {column_value(source, 2 * pair), column_value(source, 2 * pair + 1)};
    }
    if (previous) {
        const Ext* src = previous + size_t(column) * pairs * 4 + 4 * pair;
        return {fold(src[0], src[1], r), fold(src[2], src[3], r)};
    }
    const auto source = in.columns[column];
    return {fold(column_value(source, 4 * pair), column_value(source, 4 * pair + 1), r),
            fold(column_value(source, 4 * pair + 2), column_value(source, 4 * pair + 3), r)};
}

struct CubicProducts {
    Products first, leading, last, at_two;
    __device__ void add(Pair a, Pair b, Pair c, Ext coefficient, bool third, bool exceptional) {
        first.add(coefficient * a.a * c.a, b.a);
        if (third) leading.add(coefficient * (a.b - a.a) * (c.b - c.a), b.b - b.a);
        if (exceptional) last.add(coefficient * a.b * c.b, b.b);
        at_two.add(coefficient * (a.b + a.b - a.a) * (c.b + c.b - c.a), b.b + b.b - b.a);
    }
    __device__ RoundCoefficients scaled(Ext weight) const {
        return {weight * first.value(), weight * leading.value(), weight * last.value(), weight * at_two.value()};
    }
};

template<bool cubic>
__global__ void partials(ProductInput in, ProductOutput out, Scratch s, const Ext* previous,
                         Ext* current, unsigned round, unsigned low_bits, unsigned retained_bits,
                         size_t pairs) {
    const Ext r = round ? out.point[round - 1] : Ext{};
    const bool exceptional = zero(s.round->right);
    RoundCoefficients sum{};
    // Reduce each high-weight band's low-weight sums before multiplying by
    // the high component. Compact bands are handled by the same CTA.
    const size_t low_span = size_t{1} << (low_bits + retained_bits);
    const size_t band_count = pairs / low_span;
    const size_t tiles = (low_span + threads - 1) / threads;
    for (size_t tile = blockIdx.x; tile < band_count * tiles; tile += gridDim.x) {
        const size_t high = tile / tiles, within = (tile % tiles) * threads + threadIdx.x;
        RoundCoefficients local{};
        if (within < low_span) {
            const size_t pair = high * low_span + within;
            Products first{}, leading{}, last{};
            CubicProducts higher{};
            Pair two[2]{};
            const bool short_product = in.column_count == 2;
            if (short_product) {
                two[0] = load(in, previous, 0, pair, pairs, round, r);
                two[1] = load(in, previous, 1, pair, pairs, round, r);
            }
            for (unsigned j = 0; j < in.term_count; ++j) {
                const ProductTerm term = in.terms[j];
                if (term.left >= in.column_count || term.right >= in.column_count ||
                    (cubic && term.third != UINT32_MAX && term.third >= in.column_count)) {
                    atomicAnd(out.valid, 0u);
                    continue;
                }
                const Pair a = short_product ? (term.left ? two[1] : two[0]) :
                    load(in, previous, term.left, pair, pairs, round, r);
                const Pair b = short_product ? (term.right ? two[1] : two[0]) :
                    load(in, previous, term.right, pair, pairs, round, r);
                const auto* factor = s.mixed ? s.mixed + j : term.coefficient;
                const Ext c = factor ? *factor : one();
                if constexpr (cubic) {
                    const bool third = term.third != UINT32_MAX;
                    const auto d = third ? load(in, previous, term.third, pair, pairs, round, r) : Pair{one(), one()};
                    higher.add(a, b, d, c, third, exceptional);
                } else {
                    first.add(factor ? c * a.a : a.a, b.a);
                    leading.add(factor ? c * (a.b - a.a) : a.b - a.a, b.b - b.a);
                    if (exceptional) last.add(factor ? c * a.b : a.b, b.b);
                }
            }
            if (current) {
                for (unsigned col = 0; col < in.column_count; ++col) {
                    const Pair value = short_product ? (col ? two[1] : two[0]) :
                        load(in, previous, col, pair, pairs, round, r);
                    auto* dest = current + size_t(col) * pairs * 2 + pair * 2;
                    dest[0] = value.a;
                    dest[1] = value.b;
                }
            }
            const Ext lo = s.low[within >> retained_bits];
            if constexpr (cubic) local = higher.scaled(lo);
            else local = {lo * first.value(), lo * leading.value(), lo * last.value()};
        }
        const RoundCoefficients band = block(local);
        if (!threadIdx.x) {
            const Ext hi = s.high[high];
            sum = plus(sum, {hi * band.first, hi * band.leading, hi * band.last, hi * band.at_two});
        }
        __syncthreads();
    }
    if (!threadIdx.x) s.partial[blockIdx.x] = sum;
}

__device__ void absorb(akita_cuda::DuplexWarp& channel, const Ext* values, unsigned count, uint8_t* proof) {
    const unsigned lane = threadIdx.x & 31;
    const Ext v = lane / 2 < count ? values[lane / 2] : Ext{};
    channel.absorb_words(lane & 1 ? v.c1 : v.c0, 2 * count);
    if (lane < count) akita_cuda::encode_extension(proof + 16 * lane, values[lane]);
}

__device__ size_t proof_offset(ProductInput in, unsigned round) {
    return size_t(round) * (in.cubic ? 64 : 48) - size_t(min(round, in.unweighted)) * 16;
}

template<bool cubic>
__device__ Ext bind(ProductInput in, ProductOutput out, Scratch s, akita_cuda::DuplexWarp& channel,
                    unsigned round, RoundCoefficients q, Round state) {
    const bool weighted = round >= in.unweighted;
    const Ext q1 = zero(state.right) ? q.last : (state.claim - state.left * q.first) * state.reciprocal;
    const Ext two{2, 0}, three{3, 0}, four{4, 0}, six{6, 0};
    const Ext twice = q.leading + q.leading;
    const Ext slope = state.right - state.left;
    Ext g[4]{};
    g[0] = state.left * q.first;
    if constexpr (cubic) {
        const Ext q3 = three * (q.at_two - q1) + q.first + six * q.leading;
        const Ext q4 = four * (q3 + q1) - six * q.at_two - q.first;
        g[1] = (state.right + slope) * q.at_two;
        g[2] = (state.right + two * slope) * q3;
        if (weighted) g[3] = (state.right + three * slope) * q4;
    } else {
        const Ext q2 = q1 + q1 - q.first + twice;
        const Ext q3 = q2 + q1 - q.first + twice + twice;
        g[1] = (state.right + slope) * q2;
        if (weighted) g[2] = (state.right + slope + slope) * q3;
    }
    const unsigned degree = (cubic ? 3 : 2) + unsigned(weighted);
    absorb(channel, g, degree, out.proof + proof_offset(in, round));
    Ext r{};
    const bool valid = channel.challenge(r);
    if (!(threadIdx.x & 31)) {
        constexpr Ext inv2{(uint64_t{1} << 63) - 29, 0}, inv6{3074457345618258593, 0};
        const Ext g1 = state.claim - g[0];
        const Ext first = g1 - g[0], second = g[1] - g1 - first;
        const Ext third = degree >= 3 ? g[2] - g[1] - (g[1] - g1) - second : Ext{};
        Ext coefficient = inv6 * third;
        if constexpr (cubic) {
            constexpr Ext inv24{14603672391686728316ull, 0};
            if (weighted) {
                const Ext fourth = g[3] - g[2] - (g[2] - g[1])
                    - (g[2] - g[1] - (g[1] - g1)) - third;
                coefficient = coefficient + (r - three) * inv24 * fourth;
            }
        }
        s.round->claim = g[0] + r * (first + (r - one()) *
            (inv2 * second + (r - two) * coefficient));
        if (weighted) s.round->scale = akita_cuda::fold(state.left, state.right, r);
        out.point[round] = r;
        if (!valid) atomicAnd(out.valid, 0u);
    }
    return r;
}

template<bool cubic>
__global__ void message(ProductInput in, ProductOutput out, Scratch s, unsigned round, unsigned blocks) {
    RoundCoefficients sum{};
    for (unsigned i = threadIdx.x; i < blocks; i += 32) sum = plus(sum, s.partial[i]);
    akita_cuda::DuplexWarp channel(*in.transcript);
    bind<cubic>(in, out, s, channel, round, warp(sum), *s.round);
    channel.store(*in.transcript);
}

__device__ void send_terminal(ProductInput in, ProductOutput out, const Ext* values) {
    const unsigned lane = threadIdx.x;
    akita_cuda::DuplexWarp channel(*in.transcript);
    for (unsigned begin = 0; begin < in.column_count; begin += 16) {
        const auto count = min(in.column_count - begin, 16u);
        const Ext value = lane / 2 < count ? values[begin + lane / 2] : Ext{};
        channel.absorb_words(lane & 1 ? value.c1 : value.c0, 2 * count);
        if (lane < count) akita_cuda::encode_extension(
            out.proof + proof_offset(in, in.variables) + size_t(begin + lane) * 16, values[begin + lane]);
    }
    channel.store(*in.transcript);
}

__global__ void finish(ProductInput in, ProductOutput out, Scratch s, const Ext* previous) {
    for (unsigned c = threadIdx.x; c < in.column_count; c += 32) {
        if (in.variables == 0) out.terminal[c] = column_value(in.columns[c], 0);
        else {
            const Pair x = previous ? Pair{previous[2 * c], previous[2 * c + 1]} :
                                       Pair{column_value(in.columns[c], 0), column_value(in.columns[c], 1)};
            out.terminal[c] = akita_cuda::fold(x.a, x.b, out.point[in.variables - 1]);
        }
    }
    __syncwarp();
    if (!threadIdx.x && out.final_claim) *out.final_claim = s.round->claim;
    if (!out.omit_terminal) send_terminal(in, out, out.terminal);
}

template<bool cubic>
__global__ void resident(ProductInput in, ProductOutput out, Scratch s, unsigned first, unsigned active_variables, const Ext* previous) {
    extern __shared__ Ext shared[];
    __shared__ Round state;
    __shared__ Ext next;
    const unsigned thread = threadIdx.x;
    const size_t width = size_t{1} << (active_variables - first), total = width * in.column_count;
    const Ext challenge = first ? out.point[first - 1] : Ext{};
    for (size_t at = thread; at < total; at += threads) {
        const unsigned col = at / width;
        const size_t i = at % width;
        const auto source = in.columns[col];
        if (!first) shared[at] = column_value(source, i);
        else if (previous) shared[at] = akita_cuda::fold(previous[2 * at], previous[2 * at + 1], challenge);
        else shared[at] = akita_cuda::fold(column_value(source, 2 * i), column_value(source, 2 * i + 1), challenge);
    }
    __syncthreads();
    unsigned side = 0;
    for (unsigned round = first; round < in.variables; ++round) {
        // Beyond the stored coordinates, the high half is identically zero.
        const bool padded_round = round >= active_variables;
        const size_t pairs = padded_round ? 1 : size_t{1} << (active_variables - round - 1);
        const unsigned bits = in.variables - round;
        const bool weighted = round >= in.unweighted;
        const unsigned consumed = weighted ? round - in.unweighted : 0;
        const unsigned retained = weighted ? 0 : in.unweighted - round - 1;
        const unsigned weights = bits - 1 - retained;
        if (!thread) {
            state = *s.round;
            state.right = weighted ? state.scale * in.anchor[consumed] : one();
            state.left = weighted ? state.scale - state.right : one();
            state.reciprocal = !weighted ? one() : zero(state.right) ? Ext{} : inverse(state.right);
        }
        __syncthreads();
        const Ext* anchor = in.anchor;
        if (weighted) anchor += consumed + 1;
        Ext* src = shared + side * total;
        Ext* dst = shared + (side ^ 1) * total;
        RoundCoefficients sum{};
        for (size_t i = thread; i < pairs; i += threads) {
            Products first_sum{}, leading{}, last{};
            CubicProducts higher{};
            for (unsigned j = 0; j < in.term_count; ++j) {
                const auto term = in.terms[j];
                if (term.left >= in.column_count || term.right >= in.column_count ||
                    (cubic && term.third != UINT32_MAX && term.third >= in.column_count)) {
                    atomicAnd(out.valid, 0u);
                    continue;
                }
                const Ext* a = src + size_t(term.left) * width + 2 * i;
                const Ext* b = src + size_t(term.right) * width + 2 * i;
                const auto* factor = s.mixed ? s.mixed + j : term.coefficient;
                const Ext coeff = factor ? *factor : one();
                const Ext a1 = padded_round ? Ext{} : a[1];
                const Ext b1 = padded_round ? Ext{} : b[1];
                if constexpr (cubic) {
                    const bool third = term.third != UINT32_MAX;
                    Pair d{one(), one()};
                    if (third) {
                        const Ext* column = src + size_t(term.third) * width + 2 * i;
                        d = {column[0], padded_round ? Ext{} : column[1]};
                    }
                    higher.add({a[0], a1}, {b[0], b1}, d, coeff, third, zero(state.right));
                } else {
                    first_sum.add(factor ? coeff * a[0] : a[0], b[0]);
                    leading.add(factor ? coeff * (a1 - a[0]) : a1 - a[0], b1 - b[0]);
                    if (zero(state.right)) last.add(factor ? coeff * a1 : a1, b1);
                }
            }
            const Ext weight = eq(anchor, weights, i >> retained);
            if constexpr (cubic) sum = plus(sum, higher.scaled(weight));
            else sum = plus(sum, {weight * first_sum.value(), weight * leading.value(), weight * last.value()});
        }
        const RoundCoefficients reduced = block(sum);
        if (thread < 32) {
            akita_cuda::DuplexWarp channel(*in.transcript);
            const Ext r = bind<cubic>(in, out, s, channel, round, reduced, state);
            if (!thread) next = r;
            channel.store(*in.transcript);
        }
        __syncthreads();
        for (size_t at = thread; at < pairs * in.column_count; at += threads) {
            const size_t col = at / pairs, i = at % pairs;
            const auto* pair = src + col * width + 2 * i;
            dst[col * width + i] = akita_cuda::fold(pair[0], padded_round ? Ext{} : pair[1], next);
        }
        __syncthreads();
        side ^= 1;
    }
    for (unsigned c = thread; c < in.column_count; c += threads)
        out.terminal[c] = shared[side * total + size_t(c) * width];
    __syncthreads();
    if (!thread && out.final_claim) *out.final_claim = s.round->claim;
    if (thread < 32 && !out.omit_terminal) send_terminal(in, out, out.terminal);
}

} // namespace

size_t product_workspace_bytes(ProductInput in) {
    return product_workspace_bytes(in, in.variables);
}

size_t product_workspace_bytes(ProductInput in, unsigned active_variables) {
    if (!supported(in) || active_variables > in.variables ||
        (active_variables != in.variables && in.unweighted != in.variables)) return 0;
    Arena arena{nullptr};
    scratch(arena, in, active_variables);
    return arena.size;
}

cudaError_t record_product(ProductInput in, ProductOutput out, void* memory, size_t bytes, cudaStream_t stream) {
    return record_product(in, out, memory, bytes, stream, in.variables);
}

cudaError_t record_product(ProductInput in, ProductOutput out, void* memory, size_t bytes,
                           cudaStream_t stream, unsigned active_variables) {
    const auto need = product_workspace_bytes(in, active_variables);
    if (!need || !memory || bytes < need || uintptr_t(memory) % alignof(Ext) || !in.columns || !in.terms ||
        !in.claim || (in.variables != in.unweighted && !in.anchor) || !in.transcript ||
        !out.proof || (in.variables && !out.point) || !out.terminal || !out.valid) return cudaErrorInvalidValue;
    Arena arena{static_cast<uint8_t*>(memory)};
    const auto s = scratch(arena, in, active_variables);
    if (in.mixing) mix_terms<<<(in.term_count + threads - 1) / threads, threads, 0, stream>>>(in, s.mixed);
    init<<<1, 1, 0, stream>>>(in, s);
    Ext* previous = nullptr;
    for (unsigned i = 0; i < in.variables; ++i) {
        const size_t resident_bytes = (size_t{1} << (active_variables - i)) * in.column_count * 2 * sizeof(Ext);
        if (resident_bytes <= tail_bytes) {
            if (in.cubic) resident<true><<<1, threads, resident_bytes, stream>>>(in, out, s, i, active_variables, previous);
            else resident<false><<<1, threads, resident_bytes, stream>>>(in, out, s, i, active_variables, previous);
            return cudaPeekAtLastError();
        }
        const bool weighted = i >= in.unweighted;
        const unsigned retained = weighted ? 0 : std::min(in.unweighted, active_variables) - i - 1;
        const unsigned weight_bits = active_variables - i - 1 - retained;
        const unsigned low = (weight_bits + 1) / 2;
        const size_t pairs = size_t{1} << (active_variables - i - 1);
        const size_t low_span = size_t{1} << (low + retained);
        const size_t tiles = (pairs / low_span) * ((low_span + threads - 1) / threads);
        const unsigned blocks = unsigned(std::min<size_t>(tiles, blocks_max));
        make_weights<<<((1u << low) + threads - 1) / threads, threads, 0, stream>>>(in, s, i, weight_bits, weighted);
        Ext* current = i == 0 ? nullptr : i & 1 ? s.first : s.second;
        if (in.cubic) {
            partials<true><<<blocks, threads, 0, stream>>>(in, out, s, previous, current, i, low, retained, pairs);
            message<true><<<1, 32, 0, stream>>>(in, out, s, i, blocks);
        } else {
            partials<false><<<blocks, threads, 0, stream>>>(in, out, s, previous, current, i, low, retained, pairs);
            message<false><<<1, 32, 0, stream>>>(in, out, s, i, blocks);
        }
        previous = current;
    }
    finish<<<1, 32, 0, stream>>>(in, out, s, previous);
    return cudaPeekAtLastError();
}

} // namespace qwen_cuda
