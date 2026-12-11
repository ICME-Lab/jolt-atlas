#include "selector.cuh"

#include "proof_wire.cuh"
#include "claim-weight.cuh"
#include <algorithm>

namespace qwen_cuda {
namespace {

using akita_cuda::fold;
__device__ constexpr Ext zero() { return {}; }
__device__ constexpr Ext one() { return {1, 0}; }

constexpr unsigned threads = 128, lanes = 16, max_blocks = 2048;
constexpr unsigned tail_bits = 8;
constexpr unsigned compact_rounds = 3, max_branches = 1u << (compact_rounds - 1);
constexpr unsigned interval_rows = 4 * threads, max_band_pairs = 1024;

struct Bin { Ext equality, numeric, form; };
struct Pair { Ext selector, linear; };
struct Samples { Ext g0, g2, g3; };
struct BooleanCoefficients { Ext constant, linear, quadratic; };
struct Coefficients { Ext linear0, linear2; BooleanCoefficients boolean; };
struct Products {
    akita_cuda::DotProduct c0, c1;
    __device__ void add(Ext a, Ext b) {
        c0.accumulate(a.c0, b.c0);
        c0.accumulate(akita_cuda::add(a.c1, a.c1), b.c1);
        c1.accumulate(a.c0, b.c1);
        c1.accumulate(a.c1, b.c0);
    }
    __device__ Ext value() const { return {c0.value(), c1.value()}; }
};
struct Accumulator {
    Products constant, linear, quadratic;
    __device__ void add_with_constant(Ext a, Ext b, Ext eq, Ext initial) {
        const Ext delta = b - a;
        constant.add(eq, initial);
        linear.add(eq, delta * (a + a - one()));
        quadratic.add(eq, delta * delta);
    }
    __device__ void add(Ext a, Ext b, Ext eq) {
        add_with_constant(a, b, eq, a * (a - one()));
    }
    __device__ BooleanCoefficients value() const {
        return {constant.value(), linear.value(), quadratic.value()};
    }
};
struct State { Ext claim, booleanity, prefix; };

struct Branch {
    Ext selector[lanes], numeric, range[4];
};

struct Workspace {
    Bin *partials, *bins;
    Ext *low, *high, *mass, *form, *scale, *range;
    Pair *large, *small;
    Branch* branches;
    Ext *weighted_forms, *initial_boolean;
    unsigned* interval_hint;
    Coefficients* sums;
    State* state;
};

struct Arena {
    uint8_t* address;
    size_t bytes{};

    template<class T> T* take(size_t count) {
        bytes = (bytes + alignof(T) - 1) & ~(alignof(T) - 1);
        T* begin = address ? reinterpret_cast<T*>(address + bytes) : nullptr;
        bytes += sizeof(T) * count;
        return begin;
    }
};

bool supported(SelectorInput in) {
    return in.row_variables && in.row_variables <= 28 && in.live &&
        in.live <= (size_t{1} << in.row_variables) && in.interval_count &&
        in.interval_count <= 65535;
}

struct EqualityTables {
    unsigned variables, count;
    unsigned offsets[29];
};

EqualityTables equality_tables(unsigned variables) {
    const unsigned rounds = variables > tail_bits ? variables - tail_bits : 0;
    EqualityTables tables{variables, rounds + 1, {}};
    for (unsigned i = 0; i < tables.count; ++i) {
        const unsigned bits = variables - i, low = (bits + 1) / 2;
        const unsigned size = (1u << low) + (1u << (bits - low));
        // Align the start of each table to the block that builds its entries.
        tables.offsets[i + 1] = tables.offsets[i] + (size + threads - 1) / threads * threads;
    }
    return tables;
}

unsigned histogram_blocks(SelectorInput in) {
    const unsigned limit = in.numeric_tiles.touched ? max_blocks : 256;
    return unsigned(std::min<size_t>((in.live + threads - 1) / threads, limit));
}

Workspace workspace(Arena& a, SelectorInput in) {
    const auto tables = equality_tables(in.row_variables);
    return {a.take<Bin>(size_t(in.interval_count) * histogram_blocks(in) * lanes),
        a.take<Bin>(size_t(in.interval_count) * lanes),
        a.take<Ext>(tables.offsets[tables.count]), nullptr,
        a.take<Ext>(lanes), a.take<Ext>(in.interval_count), a.take<Ext>(1), a.take<Ext>(4),
        a.take<Pair>(2 * ((in.live + 15) / 16)), a.take<Pair>(2 * ((in.live + 7) / 8)),
        a.take<Branch>(max_branches), a.take<Ext>(size_t(in.interval_count) * max_branches), a.take<Ext>(lanes),
        a.take<unsigned>((in.live + interval_rows - 1) / interval_rows), a.take<Coefficients>(max_blocks),
        a.take<State>(1)};
}

__device__ Ext equality(const Ext* point, unsigned count, size_t i) {
    Ext out = one();
    for (unsigned bit = 0; bit < count; ++bit, i >>= 1)
        out = out * (i & 1 ? point[bit] : one() - point[bit]);
    return out;
}

__device__ Ext uniform_sum(Ext value) {
    for (unsigned step = 16; step; step >>= 1) {
        const Ext other{__shfl_xor_sync(0xffffffff, value.c0, step),
                        __shfl_xor_sync(0xffffffff, value.c1, step)};
        value = value + other;
    }
    return value;
}

__global__ void build_equality_tables(Ext* output, const Ext* anchor, EqualityTables tables) {
    const unsigned start = blockIdx.x * blockDim.x;
    unsigned table = 0;
    while (start >= tables.offsets[table + 1]) ++table;
    const unsigned bits = tables.variables - table, low = (bits + 1) / 2;
    const unsigned first = 1u << low;
    const unsigned index = start + threadIdx.x - tables.offsets[table];
    if (index < first)
        output[start + threadIdx.x] = equality(anchor + table, low, index);
    else if (index - first < (1u << (bits - low)))
        output[start + threadIdx.x] = equality(anchor + table + low, bits - low, index - first);
}

__device__ Ext row_equality(Workspace w, unsigned remaining, size_t row) {
    const unsigned low = (remaining + 1) / 2;
    return w.low[row & ((size_t{1} << low) - 1)] * w.high[row >> low];
}

__device__ Bin peer_sum(Bin value, unsigned peers, unsigned lane) {
    const unsigned lower = peers & ((1u << lane) - 1), rank = __popc(lower), count = __popc(peers);
    for (unsigned step = 1; step < count; step <<= 1) {
        const unsigned target = rank + step < count ? rank + step : rank;
        unsigned from;
        asm("fns.b32 %0, %1, 0, %2;" : "=r"(from) : "r"(peers), "r"(target + 1));
        const auto load = [&](Ext x) {
            return Ext{__shfl_sync(peers, x.c0, from), __shfl_sync(peers, x.c1, from)};
        };
        const Bin next{load(value.equality), load(value.numeric), load(value.form)};
        if (target != rank)
            value = {value.equality + next.equality, value.numeric + next.numeric, value.form + next.form};
    }
    return value;
}

__global__ void validate_intervals(SelectorInput in, SelectorOutput out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= in.interval_count) return;
    const SelectorInterval here = in.intervals[i];
    const size_t expected = i ? in.intervals[i - 1].end : 0;
    if (here.begin != expected || (i + 1 == in.interval_count && here.end != in.live))
        atomicAnd(out.valid, 0u);
}

__global__ void histogram(SelectorInput in, SelectorOutput out, Workspace w) {
    __shared__ Bin bins[threads / 32][lanes];
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane < lanes) bins[warp][lane] = {};
    __syncwarp();
    const SelectorInterval range = in.intervals[blockIdx.y];
    const bool good = range.begin < range.end && range.end <= in.live && range.width >= 1 && range.width <= 4 &&
        bool(range.form_weight) == bool(range.form_lanes);
    if (!good && threadIdx.x == 0 && blockIdx.x == 0) atomicAnd(out.valid, 0u);
    const size_t size = good ? range.end - range.begin : 0;
    for (size_t base = size_t(blockIdx.x) * threads; base < size; base += size_t(gridDim.x) * threads) {
        const size_t at = base + threadIdx.x;
        const unsigned key = at < size ? in.keys[range.begin + at] : lanes;
        if (at < size && key >= lanes) atomicAnd(out.valid, 0u);
        const unsigned peers = __match_any_sync(0xffffffff, min(key, lanes));
        if (key < lanes) {
            const auto cell = in.numeric_start + range.begin + at;
            Ext numeric{};
            if (in.numeric_tiles.touched && !in.numeric_tiles.touched[cell / claim_weight_tile_rows]) {
                numeric = claim_tile_weight(in.numeric_tiles, cell);
                in.numeric[cell] = numeric;
            } else if (range.digit) {
                numeric = range.digit[at];
            }
            if (range.address) numeric = numeric + range.address[at];
            const Ext form = range.form_weight ? range.form_weight[at] : zero();
            const Bin sum = peer_sum({row_equality(w, in.row_variables, range.begin + at), numeric, form}, peers, lane);
            if (unsigned(__ffs(peers) - 1) == lane) {
                Bin& bin = bins[warp][key];
                bin = {bin.equality + sum.equality, bin.numeric + sum.numeric, bin.form + sum.form};
            }
        }
        __syncwarp();
    }
    __syncthreads();
    if (threadIdx.x < lanes) {
        Bin total{};
        for (unsigned i = 0; i < threads / 32; ++i) {
            const Bin b = bins[i][lane];
            total = {total.equality + b.equality, total.numeric + b.numeric, total.form + b.form};
        }
        w.partials[(size_t(blockIdx.y) * gridDim.x + blockIdx.x) * lanes + lane] = total;
    }
}

__global__ void merge(Workspace w, unsigned blocks) {
    const unsigned lane = threadIdx.x, key = blockIdx.x;
    Bin sum{};
    for (unsigned j = lane; j < blocks; j += 32) {
        const Bin x = w.partials[(size_t(blockIdx.y) * blocks + j) * lanes + key];
        sum = {sum.equality + x.equality, sum.numeric + x.numeric, sum.form + x.form};
    }
    const Bin total{uniform_sum(sum.equality), uniform_sum(sum.numeric), uniform_sum(sum.form)};
    if (!lane) w.bins[size_t(blockIdx.y) * lanes + key] = total;
}

__device__ void absorb(akita_cuda::DuplexWarp& channel, const Ext* values, unsigned count, uint8_t* proof) {
    const unsigned lane = threadIdx.x & 31;
    const Ext v = lane / 2 < count ? values[lane / 2] : zero();
    channel.absorb_words(lane & 1 ? v.c1 : v.c0, 2 * count);
    if (lane < count) akita_cuda::encode_extension(proof + 16 * lane, values[lane]);
}

__device__ Ext evaluate(Samples g, Ext claim, Ext x) {
    constexpr Ext inv2{(uint64_t{1} << 63) - 29, 0}, inv6{3074457345618258593, 0}, two{2, 0};
    const Ext g1 = claim - g.g0;
    const Ext first = g1 - g.g0, second = g.g2 - g1 - first;
    const Ext third = g.g3 - g.g2 - (g.g2 - g1) - second;
    return g.g0 + x * (first + (x - one()) * (inv2 * second + (x - two) * inv6 * third));
}

__device__ Ext lane_table(const Ext* table, unsigned mode, const Ext* point, unsigned bound, unsigned item) {
    Ext sum{};
    for (unsigned low = 0; low < (1u << bound); ++low) {
        const unsigned key = (item << bound) | low;
        const Ext value = table ? table[key] : mode == 0 ? Ext{key, 0} : Ext{key >= (1u << mode), 0};
        sum = sum + value * equality(point, bound, low);
    }
    return sum;
}

__global__ void lane_rounds(SelectorInput in, SelectorOutput out, Workspace w) {
    const unsigned lane = threadIdx.x, key = lane & 15;
    __shared__ Ext anchor[lanes], point[4];
    if (lane < lanes) anchor[key] = equality(in.anchor, 4, key);
    __syncwarp();
    Ext equal{}, numeric{}, ranges[4]{}, root{};
    for (unsigned i = 0; i < in.interval_count; ++i) {
        const auto interval = in.intervals[i];
        const Bin b = w.bins[size_t(i) * lanes + key];
        equal = equal + b.equality;
        numeric = numeric + b.numeric;
        if (interval.width >= 1 && interval.width < 4) ranges[interval.width] = ranges[interval.width] + b.equality;
        if (interval.form_lanes) root = root + b.form * interval.form_lanes[key];
    }
    const Ext gamma = *in.gamma, beta = *in.beta, tag = *in.range_tag;
    const Ext hamming = uniform_sum(lane < lanes ? gamma * equal : zero());
    Ext claim = hamming + uniform_sum(lane < lanes ? root + numeric * Ext{key, 0} : zero());
    akita_cuda::DuplexWarp channel(*in.transcript);
    absorb(channel, &claim, 1, out.proof);
    if (!lane) { *out.root = claim; *out.hamming = hamming; }
    Ext mass = one();
    for (unsigned bound = 0; bound < 4; ++bound) {
        const unsigned item = key >> bound, left = item & ~1u;
        Ext linear[2];
        for (unsigned side = 0; side < 2; ++side) {
            const unsigned pos = left + side;
            Ext result = gamma * equal + numeric * lane_table(nullptr, 0, point, bound, pos);
            for (unsigned width = 1; width < 4; ++width)
                result = result + tag * ranges[width] * lane_table(nullptr, width, point, bound, pos);
            for (unsigned i = 0; i < in.interval_count; ++i) {
                const auto* table = in.intervals[i].form_lanes;
                if (table) result = result + w.bins[size_t(i) * lanes + key].form *
                    lane_table(table, 0, point, bound, pos);
            }
            linear[side] = result;
        }
        const Ext e0 = lane_table(anchor, 0, point, bound, left);
        const Ext e1 = lane_table(anchor, 0, point, bound, left + 1);
        Ext messages[3];
        for (unsigned i = 0; i < 3; ++i) {
            const Ext t{i ? i + 1 : 0, 0};
            const Ext v = mass * (item & 1 ? t : one() - t);
            messages[i] = uniform_sum(lane < lanes ? v * (fold(linear[0], linear[1], t)
                + beta * equal * fold(e0, e1, t) * (v - one())) : zero());
        }
        absorb(channel, messages, 3, out.proof + 16 + 48 * bound);
        Ext r{};
        const bool valid = channel.challenge(r);
        if (!lane) {
            point[bound] = out.point[bound] = r;
            if (!valid) atomicAnd(out.valid, 0u);
        }
        __syncwarp();
        mass = mass * (item & 1 ? r : one() - r);
        claim = evaluate({messages[0], messages[1], messages[2]}, claim, r);
    }
    if (lane < lanes) w.mass[lane] = mass;
    if (lane < 4) w.range[lane] = lane ? tag * lane_table(nullptr, lane, point, 4, 0) : zero();
    if (!lane) {
        *w.state = {claim, beta * lane_table(anchor, 0, point, 4, 0), one()};
        *w.scale = lane_table(nullptr, 0, point, 4, 0);
    }
    channel.store(*in.transcript);
}

__global__ void forms(SelectorInput in, SelectorOutput out, Workspace w) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < in.interval_count) {
        const auto* table = in.intervals[i].form_lanes;
        w.form[i] = table ? lane_table(table, 0, out.point, 4, 0) : zero();
    }
}

__device__ unsigned locate(SelectorInput in, size_t i) {
    unsigned low = 0, high = in.interval_count;
    while (low < high) {
        const unsigned mid = (low + high) / 2;
        if (i < in.intervals[mid].end) high = mid;
        else low = mid + 1;
    }
    return low;
}

__global__ void interval_hints(SelectorInput in, Workspace w, size_t count) {
    for (size_t tile = size_t(blockIdx.x) * threads + threadIdx.x; tile < count;
         tile += size_t(gridDim.x) * threads) {
        const size_t first = tile * interval_rows;
        const unsigned interval = locate(in, first);
        w.interval_hint[tile] = interval < in.interval_count &&
            min(first + interval_rows, in.live) <= in.intervals[interval].end ? interval : in.interval_count;
    }
}

__global__ void compact_tables(SelectorInput in, SelectorOutput out, Workspace w, unsigned round) {
    const unsigned branches = 1u << round;
    for (size_t i = blockIdx.x * size_t(threads) + threadIdx.x;
         i < max(size_t(branches * lanes), size_t(branches) * in.interval_count);
         i += size_t(gridDim.x) * threads) {
        const unsigned branch = i & (branches - 1);
        const size_t item = i >> round;
        const Ext binding = equality(out.point + 4, round, branch);
        if (item < lanes) {
            const Ext mass = w.mass[item];
            w.branches[branch].selector[item] = binding * mass;
            if (!round) w.initial_boolean[item] = mass * (mass - one());
            if (!item) {
                auto& values = w.branches[branch];
                values.numeric = binding * *w.scale;
                const Ext weight = binding * equality(in.anchor + 4, round, branch);
                for (unsigned bits = 1; bits < 4; ++bits) values.range[bits] = weight * w.range[bits];
            }
        }
        if (item < in.interval_count) w.weighted_forms[i] = binding * w.form[item];
    }
}

template<unsigned bound>
__device__ Pair compact_row(SelectorInput in, Workspace w, size_t row, Ext eq, Ext gamma, unsigned hint) {
    Pair result{};
    Ext range_weight = gamma;
    const size_t first = row << bound;
    #pragma unroll
    for (unsigned branch = 0; branch < (1u << bound); ++branch) {
        const size_t i = first + branch;
        if (i >= in.live) break;
        const unsigned index = hint == in.interval_count ? locate(in, i) : hint;
        if (index == in.interval_count) continue;
        const auto range = in.intervals[index];
        if (i < range.begin || range.width < 1 || range.width > 4) continue;
        const auto& weights = w.branches[branch];
        const unsigned key = in.keys[i];
        if (key < lanes) result.selector = result.selector + weights.selector[key];
        if (range.width < 4) range_weight = range_weight + weights.range[range.width];
        const size_t offset = i - range.begin;
        Ext numeric{};
        if (range.digit) numeric = range.digit[offset];
        if (range.address) numeric = numeric + range.address[offset];
        if (range.digit || range.address) result.linear = result.linear + numeric * weights.numeric;
        if (range.form_weight) {
            const Ext form = w.weighted_forms[(size_t(index) << bound) + branch];
            result.linear = result.linear + range.form_weight[offset] * form;
        }
    }
    result.linear = result.linear + range_weight * eq;
    return result;
}

__device__ Pair fold_pair(Pair a, Pair b, Ext r) {
    return {fold(a.selector, b.selector, r), fold(a.linear, b.linear, r)};
}

__device__ BooleanCoefficients warp_boolean(BooleanCoefficients a) {
    return {uniform_sum(a.constant), uniform_sum(a.linear), uniform_sum(a.quadratic)};
}

__device__ Coefficients add_coefficients(Coefficients a, Coefficients b) {
    return {a.linear0 + b.linear0, a.linear2 + b.linear2,
        {a.boolean.constant + b.boolean.constant, a.boolean.linear + b.boolean.linear,
         a.boolean.quadratic + b.boolean.quadratic}};
}

__device__ Coefficients warp_coefficients(Coefficients a) {
    return {uniform_sum(a.linear0), uniform_sum(a.linear2), warp_boolean(a.boolean)};
}

__device__ Coefficients reduce(Coefficients a) {
    __shared__ Coefficients warp[threads / 32];
    const unsigned lane = threadIdx.x & 31, group = threadIdx.x / 32;
    a = warp_coefficients(a);
    if (!lane) warp[group] = a;
    __syncthreads();
    return warp_coefficients(lane < threads / 32 ? warp[lane] : Coefficients{});
}

__device__ Samples samples(Coefficients c, State state, Ext anchor) {
    // Multiply the Booleanity quadratic by the current equality factor only
    // after summing over the Boolean suffix. The lookup term is unweighted.
    const Ext beta = state.booleanity * state.prefix, low = one() - anchor, slope = anchor - low;
    const Ext g0 = c.linear0 + beta * low * c.boolean.constant, g1 = state.claim - g0;
    const Ext q = c.linear2 + beta * (low * c.boolean.quadratic + slope * c.boolean.linear);
    const Ext v = beta * slope * c.boolean.quadratic;
    return {g0, g1 + g1 - g0 + q + q + Ext{6, 0} * v,
            Ext{3, 0} * g1 - g0 - g0 + Ext{6, 0} * q + Ext{24, 0} * v};
}

template<unsigned mode>
__global__ void row_partials(SelectorInput in, SelectorOutput out, Workspace w, unsigned round,
                             const Pair* previous, Pair* current, size_t active,
                             size_t pairs, unsigned low_bits, size_t band_pairs) {
    const size_t mask = (size_t{1} << low_bits) - 1;
    const unsigned lane = threadIdx.x & 31;
    const Ext r = mode >= compact_rounds ? out.point[round + 3] : zero();
    const Ext anchor = in.anchor[round + 4], a0 = one() - anchor;
    const Ext gamma = *in.gamma * w.state->prefix;
    Products linear0{}, linear2{};
    BooleanCoefficients boolean{};
    for (size_t band = blockIdx.x; band * band_pairs < pairs; band += gridDim.x) {
        const size_t begin = band * band_pairs, end = min(begin + band_pairs, pairs);
        const Ext high = w.high[begin >> low_bits];
        Accumulator sum{};
        for (size_t i = begin + threadIdx.x; i < end; i += threads) {
            const Ext low = w.low[i & mask];
            Pair a, b;
            if constexpr (mode >= compact_rounds) {
                a = fold_pair(previous[4 * i], previous[4 * i + 1], r);
                if (2 * i + 1 < active)
                    b = fold_pair(previous[4 * i + 2], previous[4 * i + 3], r);
                else
                    b = {zero(), gamma * low * high * anchor};
            } else {
                const size_t row = (2 * i) << mode;
                // Each source group is aligned and fits in one interval-hint tile.
                const unsigned hint = w.interval_hint[row / interval_rows];
                const Ext eq = low * high;
                a = compact_row<mode>(in, w, 2 * i, eq * a0, gamma, hint);
                b = compact_row<mode>(in, w, 2 * i + 1, eq * anchor, gamma, hint);
            }
            if constexpr (mode + 1 >= compact_rounds) {
                current[2 * i] = a;
                current[2 * i + 1] = b;
            }
            linear0.add(a.selector, a.linear);
            linear2.add(b.selector - a.selector, b.linear - a.linear);
            if constexpr (mode == 0) {
                const unsigned key = in.keys[2 * i];
                sum.add_with_constant(a.selector, b.selector, low, key < lanes ? w.initial_boolean[key] : zero());
            } else {
                sum.add(a.selector, b.selector, low);
            }
        }
        const auto local = warp_boolean(sum.value());
        if (!lane) {
            boolean.constant = boolean.constant + local.constant * high;
            boolean.linear = boolean.linear + local.linear * high;
            boolean.quadratic = boolean.quadratic + local.quadratic * high;
        }
    }
    const auto total = reduce({linear0.value(), linear2.value(), boolean});
    if (!threadIdx.x) w.sums[blockIdx.x] = total;
}

__device__ Ext round_message(SelectorInput in, SelectorOutput out, Workspace w,
                             akita_cuda::DuplexWarp& channel, unsigned round, Samples total) {
    const Ext values[]{total.g0, total.g2, total.g3};
    const unsigned coordinate = round + 4;
    absorb(channel, values, 3, out.proof + 16 + 48 * coordinate);
    Ext r{};
    const bool valid = channel.challenge(r);
    if (!(threadIdx.x & 31)) {
        const Ext a = in.anchor[coordinate];
        w.state->claim = evaluate(total, w.state->claim, r);
        w.state->prefix = w.state->prefix * fold(one() - a, a, r);
        out.point[coordinate] = r;
        if (!valid) atomicAnd(out.valid, 0u);
    }
    return r;
}

__global__ void message(SelectorInput in, SelectorOutput out, Workspace w, unsigned round, unsigned blocks) {
    Coefficients acc{};
    for (unsigned i = threadIdx.x; i < blocks; i += 32) acc = add_coefficients(acc, w.sums[i]);
    const Samples total = samples(warp_coefficients(acc), *w.state, in.anchor[4 + round]);
    akita_cuda::DuplexWarp channel(*in.transcript);
    round_message(in, out, w, channel, round, total);
    channel.store(*in.transcript);
}

__global__ void tail(SelectorInput in, SelectorOutput out, Workspace w, unsigned first, const Pair* previous) {
    __shared__ Pair work[2][1u << tail_bits];
    __shared__ Ext challenge;
    const unsigned lane = threadIdx.x;
    unsigned count = 1u << (in.row_variables - first);
    const Ext r = first ? out.point[first + 3] : zero();
    const Ext gamma = *in.gamma * w.state->prefix;
    const size_t active = ((in.live - 1) >> first) + 1;
    for (unsigned i = lane; i < count; i += threads) {
        const Ext eq = equality(in.anchor + 4 + first, in.row_variables - first, i);
        if (i >= active) work[0][i] = {zero(), gamma * eq};
        else if (previous) work[0][i] = fold_pair(previous[2 * i], previous[2 * i + 1], r);
        else {
            const unsigned hint = w.interval_hint[(size_t(i) << first) / interval_rows];
            if (!first) work[0][i] = compact_row<0>(in, w, i, eq, gamma, hint);
            else if (first == 1) work[0][i] = compact_row<1>(in, w, i, eq, gamma, hint);
            else work[0][i] = compact_row<2>(in, w, i, eq, gamma, hint);
        }
    }
    __syncthreads();
    akita_cuda::DuplexWarp channel(*in.transcript);
    unsigned side = 0;
    for (unsigned round = first; round < in.row_variables; ++round) {
        Accumulator sum{};
        Products linear0{}, linear2{};
        const unsigned remaining = in.row_variables - round;
        const Ext* anchor = in.anchor + 4 + round;
        for (unsigned i = lane; i < count / 2; i += threads) {
            const auto a = work[side][2 * i], b = work[side][2 * i + 1];
            linear0.add(a.selector, a.linear);
            linear2.add(b.selector - a.selector, b.linear - a.linear);
            sum.add(a.selector, b.selector, equality(anchor + 1, remaining - 1, i));
        }
        const auto total = reduce({linear0.value(), linear2.value(), sum.value()});
        if (lane < 32) {
            const Ext next = round_message(in, out, w, channel, round, samples(total, *w.state, *anchor));
            if (!lane) challenge = next;
        }
        __syncthreads();
        count /= 2;
        for (unsigned i = lane; i < count; i += threads)
            work[side ^ 1][i] = fold_pair(work[side][2 * i], work[side][2 * i + 1], challenge);
        __syncthreads();
        side ^= 1;
    }
    if (lane < 32) {
        const Pair result = work[side][0];
        absorb(channel, &result.selector, 1, out.proof + 16 + 48 * (4 + in.row_variables));
        channel.store(*in.transcript);
        if (!lane) {
            *out.value = result.selector;
            const Ext expected = result.selector * (result.linear
                + w.state->booleanity * w.state->prefix * (result.selector - one()));
            if (expected.c0 != w.state->claim.c0 || expected.c1 != w.state->claim.c1) atomicAnd(out.valid, 0u);
        }
    }
}

__global__ void mark_selector(uint64_t* clock) {
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    *clock = now;
}

unsigned grid(size_t n) { return unsigned(std::min<size_t>((n + threads - 1) / threads, max_blocks)); }

} // namespace

size_t selector_workspace_bytes(SelectorInput in) {
    if (!supported(in)) return 0;
    Arena a{nullptr};
    workspace(a, in);
    return a.bytes;
}

cudaError_t record_selector(SelectorInput in, SelectorOutput out, void* memory, size_t bytes, cudaStream_t stream) {
    const auto need = selector_workspace_bytes(in);
    if (!need || bytes < need || !memory || uintptr_t(memory) % alignof(Ext) ||
        !in.keys || !in.intervals || !in.anchor || !in.gamma || !in.beta || !in.range_tag ||
        !in.transcript || !out.proof || !out.point || !out.value || !out.root || !out.hamming || !out.valid ||
        (in.numeric_tiles.touched && (!in.numeric || !in.numeric_tiles.offsets || !in.numeric_tiles.forms)))
        return cudaErrorInvalidValue;
    Arena a{static_cast<uint8_t*>(memory)};
    const auto w = workspace(a, in);
    const auto tables = equality_tables(in.row_variables);
    auto* const equalities = w.low;
    auto histogram_work = w;
    histogram_work.high = equalities + (size_t{1} << ((in.row_variables + 1) / 2));
    if (in.timing) mark_selector<<<1, 1, 0, stream>>>(in.timing);
    build_equality_tables<<<tables.offsets[tables.count] / threads, threads, 0, stream>>>(
        equalities, in.anchor + 4, tables);
    const size_t hint_count = (in.live + interval_rows - 1) / interval_rows;
    interval_hints<<<grid(hint_count), threads, 0, stream>>>(in, w, hint_count);
    validate_intervals<<<grid(in.interval_count), threads, 0, stream>>>(in, out);
    const unsigned bins = histogram_blocks(in);
    histogram<<<dim3(bins, in.interval_count), threads, 0, stream>>>(in, out, histogram_work);
    merge<<<dim3(lanes, in.interval_count), 32, 0, stream>>>(w, bins);
    lane_rounds<<<1, 32, 0, stream>>>(in, out, w);
    forms<<<grid(in.interval_count), threads, 0, stream>>>(in, out, w);
    if (in.timing) mark_selector<<<1, 1, 0, stream>>>(in.timing + 1);
    const unsigned first = in.row_variables > tail_bits ? in.row_variables - tail_bits : 0;
    const auto prepare_compact = [&](unsigned bound) {
        const size_t items = size_t{1} << bound;
        compact_tables<<<grid(items * std::max(size_t{lanes}, size_t(in.interval_count))), threads, 0, stream>>>(
            in, out, w, bound);
    };
    Pair* previous = nullptr;
    for (unsigned round = 0; round < first; ++round) {
        const unsigned suffix = in.row_variables - round - 1;
        const size_t active = ((in.live - 1) >> round) + 1, pairs = (active + 1) / 2;
        const unsigned low_bits = (suffix + 1) / 2;
        auto round_work = w;
        round_work.low = equalities + tables.offsets[round + 1];
        round_work.high = round_work.low + (size_t{1} << low_bits);
        const size_t band_pairs = std::min(size_t{1} << low_bits, size_t{max_band_pairs});
        const unsigned blocks = unsigned(std::min((pairs + band_pairs - 1) / band_pairs, size_t{max_blocks}));
        Pair* current = round & 1 ? w.large : w.small;
        if (round < compact_rounds) prepare_compact(round);
        if (!round)
            row_partials<0><<<blocks, threads, 0, stream>>>(in, out, round_work, round, previous, current, active, pairs, low_bits, band_pairs);
        else if (round == 1)
            row_partials<1><<<blocks, threads, 0, stream>>>(in, out, round_work, round, previous, current, active, pairs, low_bits, band_pairs);
        else if (round == 2)
            row_partials<2><<<blocks, threads, 0, stream>>>(in, out, round_work, round, previous, current, active, pairs, low_bits, band_pairs);
        else
            row_partials<3><<<blocks, threads, 0, stream>>>(in, out, round_work, round, previous, current, active, pairs, low_bits, band_pairs);
        message<<<1, 32, 0, stream>>>(in, out, w, round, blocks);
        if (round + 1 >= compact_rounds) previous = current;
    }
    if (!previous) prepare_compact(first);
    tail<<<1, threads, 0, stream>>>(in, out, w, first, previous);
    if (in.timing) mark_selector<<<1, 1, 0, stream>>>(in.timing + 2);
    return cudaPeekAtLastError();
}

} // namespace qwen_cuda
