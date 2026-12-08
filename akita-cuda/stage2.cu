#include "duplex.cuh"
#include "workspace.cuh"
#include "stage2_math.cuh"
#include "kernel_common.cuh"
#include "opening_kernels.cuh"

#include <algorithm>
#include <new>
#include <stdexcept>
#include <vector>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 256;
constexpr unsigned tail_entries = 2 * threads;

struct Factors {
    const Ext* coefficients;
    const Ext* lanes;
    unsigned bits;

    __device__ __forceinline__ Ext at(size_t i) const {
        if (!coefficients) return {};
        const size_t mask = (size_t{1} << bits) - 1;
        return coefficients[i & mask] * lanes[i >> bits];
    }
};

struct Trace {
    const Ext* rows;
    const uint32_t* offsets;
    const TraceTerm* terms;
    unsigned live_lanes, bits;
    unsigned source_lanes{};
    const Ext* norm_coefficients{};
    const Ext* norm_lanes{};

    __host__ __device__ bool present() const { return rows || norm_coefficients; }
    __device__ const Ext* source(unsigned index) const {
        return index < source_lanes ? rows + (size_t(index) << bits) : norm_coefficients;
    }
    __device__ uint32_t begin(size_t lane) const { return offsets ? offsets[lane] : 0; }
    __device__ uint32_t end(size_t lane) const { return offsets ? offsets[lane + 1] : 0; }

    __device__ __forceinline__ Ext at(size_t i) const {
        const size_t lane = i >> bits;
        if (lane >= live_lanes) return {};
        if (rows && !offsets) return rows[lane];
        const size_t coefficient = i & ((size_t{1} << bits) - 1);
        Ext value = norm_coefficients ? norm_coefficients[coefficient] * norm_lanes[lane] : Ext{};
        for (uint32_t j = begin(lane), last = end(lane); j < last; ++j) {
            const auto term = terms[j];
            value = value + source(term.source_lane)[coefficient] * term.factor;
        }
        return value;
    }
};

constexpr uint32_t missing = UINT32_MAX;

struct SparsePair {
    uint32_t parent, left, right;
};

struct SparseRound {
    const SparsePair* pairs;
    const SparseWeight* weights;
    unsigned count;

    __device__ SparseWeight get(uint32_t slot) const {
        return slot == missing ? SparseWeight{} : weights[slot];
    }
};

struct State {
    Ext claim, prefix, challenge;
    Ext second_challenge;
    Duplex transcript;
    bool valid;
};

struct Folded {
    Ext* witness{};
    Ext* linear{};
    size_t live{};

    __device__ Ext at(const Ext* values, size_t i) const {
        return values && i < live ? values[i] : Ext{};
    }
};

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

constexpr unsigned max_prefix_rounds = 6;

struct CompactPrefix {
    uint16_t* classes{};
    PrefixMass* histogram_shards{};
    Ext* histogram{};
    Ext* quads{};
    PrefixMass* moment_shards{};
    Ext* moments[2]{};
    unsigned rounds{};
    unsigned digit_bits{}, coefficient_bits{};
    unsigned histograms{}, shards{};
    size_t octets{}, moment_count{};

    AKITA_HD unsigned class_count() const { return 1u << (4 * digit_bits); }
    AKITA_HD QuadLayout layout() const { return {digit_bits}; }
    AKITA_HD unsigned histogram_count() const {
        const unsigned r = layout().radix();
        return 2 * class_count() + r * r * r * r;
    }
    __device__ unsigned code(size_t index) const {
        return classes[index];
    }
};

__device__ Ext scale_digit(Ext weight, int digit) {
    const auto magnitude = uint64_t(digit < 0 ? -digit : digit);
    Ext result{reduce(wide(weight.c0, magnitude)), reduce(wide(weight.c1, magnitude))};
    return digit < 0 ? Ext{} - result : result;
}

__device__ __forceinline__ void add_prefix_sum(PrefixSum& sum, uint64_t value) {
    if (value) {
        atomicAdd(&sum.low, uint32_t(value));
        atomicAdd(&sum.high, value >> 32);
    }
}

__device__ __forceinline__ void add_prefix_mass(PrefixMass& mass, Ext value) {
    add_prefix_sum(mass.c0, value.c0);
    add_prefix_sum(mass.c1, value.c1);
}

__device__ void prefix_count(unsigned active, PrefixMass* histogram, unsigned bin, Ext weight) {
    const unsigned group = __match_any_sync(active, bin);
    if (__popc(group) > 1) {
        weight = {warp_field_sum(group, weight.c0), warp_field_sum(group, weight.c1)};
    }
    if (threadIdx.x % 32 == unsigned(__ffs(group) - 1)) add_prefix_mass(histogram[bin], weight);
}

__device__ void accumulate_class_moment(CompactPrefix prefix, PrefixMass* target, Ext weight,
                                        unsigned even, unsigned odd) {
    const bool overlap = prefix.coefficient_bits < 8;
    const unsigned active = __activemask();
    const unsigned group = overlap ? __match_any_sync(active, reinterpret_cast<uint64_t>(target)) : active;
    const bool reduce_group = overlap && __popc(group) > 1;
    const bool leader = !reduce_group || threadIdx.x % 32 == unsigned(__ffs(group) - 1);
    const auto contribute = [&](unsigned offset, int digit) {
        Ext value = digit ? scale_digit(weight, digit) : Ext{};
        if (reduce_group) value = {warp_field_sum(group, value.c0), warp_field_sum(group, value.c1)};
        if (leader) add_prefix_mass(target[offset], value);
    };
    const auto layout = prefix.layout();
    for (unsigned j = 0; j < 4; ++j) {
        contribute(j, layout.digit(even, j));
        contribute(j + 4, layout.digit(odd, j));
    }
}

// Match CompactQuotientPrefix: a single packed digit pass builds the two
// quad codes per octet, weighted norm histograms and relation source masses.
__global__ void scan_prefix(Stage2Input input, CompactPrefix prefix, const Ext* low, const Ext* high) {
    const size_t octet = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned even = 0, odd = 0, difference = 0;
    bool nonzero = false;
    if (octet < prefix.octets) {
        const auto layout = prefix.layout();
        const unsigned bias = 1u << (prefix.digit_bits - 1);
        const size_t start = 8 * octet;
        unsigned packed = 0;
        if (start + 8 <= input.live_digits) {
            const auto* bytes = digit_bytes(input) + octet * prefix.digit_bits;
            for (unsigned j = 0; j < prefix.digit_bits; ++j) packed |= unsigned(bytes[j]) << (8 * j);
        } else {
            for (unsigned j = 0; j < 8; ++j) {
                packed |= (unsigned(read_digit(input, start + j)) & layout.mask()) << (j * prefix.digit_bits);
            }
        }
        nonzero = packed != 0;
        const unsigned quad_bits = 4 * prefix.digit_bits;
        const unsigned quad_mask = (1u << quad_bits) - 1;
        const unsigned pair_signs = bias | (bias << prefix.digit_bits);
        const unsigned signs = pair_signs | (pair_signs << (2 * prefix.digit_bits));
        even = (packed & quad_mask) ^ signs;
        odd = (packed >> quad_bits) ^ signs;
        for (unsigned j = 0, stride = 1; j < 4; ++j, stride *= layout.radix()) {
            const unsigned shift = j * prefix.digit_bits;
            const unsigned a = (even >> shift) & layout.mask();
            const unsigned b = (odd >> shift) & layout.mask();
            difference += (b + layout.mask() - a) * stride;
        }
        prefix.classes[2 * octet] = uint16_t(even);
        prefix.classes[2 * octet + 1] = uint16_t(odd);
    }

    const unsigned active = __ballot_sync(0xffffffffu, nonzero);
    if (!nonzero) return;
    const Ext weight = low[threadIdx.x] * high[blockIdx.x];
    PrefixMass* histogram = prefix.histogram_shards + (blockIdx.x % prefix.histograms) * prefix.histogram_count();
    prefix_count(active, histogram, even, weight);
    prefix_count(active, histogram + prefix.class_count(), odd, weight);
    prefix_count(active, histogram + 2 * prefix.class_count(), difference, weight);

    const size_t start = 8 * octet;
    const size_t width = size_t{1} << input.coefficient_bits;
    const size_t lane = start >> input.coefficient_bits;
    const size_t coefficient = start & (width - 1);
    PrefixMass* masses = prefix.moment_shards + (lane % prefix.shards) * prefix.moment_count + coefficient;
    accumulate_class_moment(prefix, masses, input.lanes[lane], even, odd);
    if (lane < input.trace.live_lanes) {
        if (input.trace.offsets) {
            for (uint32_t i = input.trace.offsets[lane]; i < input.trace.offsets[lane + 1]; ++i) {
                const auto term = input.trace.terms[i];
                accumulate_class_moment(prefix, masses + (size_t(term.source_lane) + 1) * width,
                                        term.factor, even, odd);
            }
        }
        if (input.trace.norm_lanes) {
            const Ext factor = input.trace.norm_lanes[lane];
            if (factor.c0 || factor.c1)
                accumulate_class_moment(prefix, masses + (size_t(input.trace.source_lanes) + 1) * width,
                                        factor, even, odd);
        }
    }
}

__global__ void merge_prefix(CompactPrefix prefix) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t bins = prefix.histogram_count();
    if (i < bins) {
        PrefixMass value{};
        for (unsigned shard = 0; shard < prefix.histograms; ++shard)
            value.merge(prefix.histogram_shards[shard * bins + i]);
        prefix.histogram[i] = value.value();
    }
    if (i < prefix.moment_count) {
        PrefixMass value{};
        for (unsigned shard = 0; shard < prefix.shards; ++shard)
            value.merge(prefix.moment_shards[shard * prefix.moment_count + i]);
        prefix.moments[0][i] = value.value();
    }
}

__global__ void prefix_range(CompactPrefix prefix, const Ext* point, const Ext* challenges,
                             unsigned round, Partial* output) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned classes = prefix.class_count();
    Partial value{};
    const Ext r0 = round > 0 ? challenges[0] : Ext{};
    const Ext r1 = round > 1 ? challenges[1] : Ext{};
    if (i < classes) {
        value = norm_class_terms(prefix.layout(), i, prefix.histogram[i], prefix.histogram[classes + i],
                                 point[1], point[2], r0, r1, round);
    } else if (round == 2 && i < prefix.histogram_count() - classes) {
        value = norm_delta_terms(prefix.layout(), i - classes, prefix.histogram[i + classes], r0, r1);
    }
    __shared__ Partial shared[threads / 32];
    const Partial sum = block_sum(value, shared);
    if (threadIdx.x == 0) output[blockIdx.x] = sum;
}

__global__ void prefix_relation(const Ext* moments, size_t count, Factors factors, Trace trace,
                                Partial* output) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    Partial value{};
    if (i < count) {
        const size_t pos = 2 * i, width = size_t{1} << factors.bits;
        const Ext* pair = pos < width ? factors.coefficients + pos
                                      : trace.source(unsigned((pos - width) >> factors.bits)) + (pos & (width - 1));
        value = relation_moment_terms(moments[pos], moments[pos + 1], pair[0], pair[1]);
    }
    __shared__ Partial shared[threads / 32];
    const Partial sum = block_sum(value, shared);
    if (threadIdx.x == 0) output[blockIdx.x] = sum;
}

__global__ void make_quad_lut(CompactPrefix prefix, const Ext* challenges, unsigned round) {
    const unsigned code = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned classes = prefix.class_count();
    const unsigned group = blockIdx.y;
    if (round == 2) {
        if (code < classes) prefix.quads[code] = prefix.layout().quad(code, challenges[0], challenges[1]);
        return;
    }
    __shared__ Ext scale;
    if (threadIdx.x == 0) scale = eq_table(challenges + 2, round - 2, group);
    __syncthreads();
    if (code < classes) prefix.quads[(group + 1) * classes + code] = prefix.quads[code] * scale;
}

struct PairLut {
    CompactPrefix prefix;
    const Ext* values;
    unsigned digit_bits;

    __device__ Ext at(Stage2Input input, size_t i) const {
        const int shift = 1 << (digit_bits - 1);
        const PackedDigitPair digits = read_digit_pair(input, 2 * i);
        const unsigned left = digits.left + shift;
        const unsigned right = digits.right + shift;
        return values[(left << digit_bits) | right];
    }
};

__global__ void make_pair_lut(Ext* values, unsigned bits, const State* state) {
    const unsigned i = threadIdx.x;
    if (i >= (1u << (2 * bits))) return;
    const int shift = 1 << (bits - 1);
    const int left = int(i >> bits) - shift;
    const int right = int(i & ((1u << bits) - 1)) - shift;
    values[i] = fold(signed_digit(left), signed_digit(right), state->challenge);
}

__host__ __device__ size_t linear_live(Stage2Input input) {
    if (!input.linear_weight) return 0;
    return input.linear_weight_live ? input.linear_weight_live : size_t{1} << input.variables;
}

__device__ Ext linear_at(Stage2Input input, size_t i) {
    return i < linear_live(input) ? input.linear_weight[i] : Ext{};
}

__device__ Ext read_witness(Stage2Input input, Folded source, PairLut lut,
                               const State* state, unsigned round, size_t i) {
    if (source.witness)
        return fold(source.at(source.witness, 2 * i), source.at(source.witness, 2 * i + 1),
                    state->challenge);
    if (lut.prefix.rounds) {
        const auto& prefix = lut.prefix;
        const size_t start = i << round;
        if (start >= input.live_digits) return {};
        if (round == 0) return signed_digit(prefix.layout().digit(prefix.code(i / 4), i % 4));
        if (round == 1) {
            return prefix.layout().pair(prefix.code(i / 2), 2 * (i % 2), state->challenge);
        }
        const unsigned count = 1u << (round - 2);
        const size_t offset = start / 4;
        const auto* table = prefix.quads + (round == 2 ? 0 : prefix.class_count());
        const size_t live_quads = 2 * prefix.octets;
        Ext value{};
        for (unsigned j = 0; j < count && offset + j < live_quads; ++j)
            value = value + table[j * prefix.class_count() + prefix.code(offset + j)];
        return value;
    }
    if (round == 0) return signed_digit(read_digit(input, i));
    if (lut.values) {
        if (round == 1) return lut.at(input, i);
        if (round == 2) return fold(lut.at(input, 2 * i), lut.at(input, 2 * i + 1), state->challenge);
        const auto left = fold(lut.at(input, 4 * i), lut.at(input, 4 * i + 1), state->second_challenge);
        const auto right = fold(lut.at(input, 4 * i + 2), lut.at(input, 4 * i + 3), state->second_challenge);
        return fold(left, right, state->challenge);
    }
    const PackedDigitPair digits = read_digit_pair(input, 2 * i);
    return fold(signed_digit(digits.left), signed_digit(digits.right), state->challenge);
}

__device__ Values read_current(Stage2Input input, Folded source, PairLut lut,
                               const State* state, unsigned round, size_t i) {
    Ext weight{};
    if (source.linear) {
        weight = fold(source.at(source.linear, 2 * i), source.at(source.linear, 2 * i + 1),
                      state->challenge);
    } else if (input.linear_weight) {
        weight = round ? fold(linear_at(input, 2 * i), linear_at(input, 2 * i + 1), state->challenge)
                       : linear_at(input, i);
    }
    return {read_witness(input, source, lut, state, round, i), weight};
}

__global__ void fold_factor(const Ext* input, Ext* output, size_t count, const State* state) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) output[i] = fold(input[2 * i], input[2 * i + 1], state->challenge);
}

__global__ void fold_trace_sources(Trace trace, Ext* output, size_t count, const State* state) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const size_t base_count = size_t(trace.source_lanes) << (trace.bits - 1);
    const bool norm = i >= base_count;
    const auto* rows = norm ? trace.norm_coefficients : trace.rows;
    const size_t pos = 2 * (norm ? i - base_count : i);
    output[i] = fold(rows[pos], rows[pos + 1], state->challenge);
}

__global__ void fold_trace_lanes(Trace trace, Ext* output, const State* state) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (2 * i >= trace.live_lanes) return;
    output[i] = fold(trace.at(2 * i), trace.at(2 * i + 1), state->challenge);
}

__global__ void make_eq_tables(const Ext* point, unsigned low_bits, unsigned high_bits,
                               Ext* low, Ext* high, unsigned active_blocks) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < (size_t{1} << low_bits)) low[i] = eq_table(point, low_bits, i);
    if (i < active_blocks) high[i] = eq_table(point + low_bits, high_bits, i);
}

// Consecutive coefficient pairs share a lane weight. During coefficient
// rounds reduce those moments within each warp before applying the lane.
__device__ __forceinline__ void add_factored_relation(Partial& partial, Ext witness_at_one,
                                                      Ext witness_delta, size_t pair,
                                                      Factors factors) {
    if (!factors.coefficients) return;
    const size_t pos = 2 * pair;
    const size_t mask = (size_t{1} << factors.bits) - 1;
    const auto* varying = factors.bits ? factors.coefficients : factors.lanes;
    const Ext left = varying[factors.bits ? pos & mask : pos];
    const Ext right = varying[factors.bits ? (pos + 1) & mask : pos + 1];
    Ext at_one = witness_at_one * right;
    Ext quadratic = witness_delta * (right - left);
    const unsigned width = factors.bits ? 1u << min(factors.bits - 1, 5u) : 32;
    for (unsigned step = width / 2; step; step >>= 1) {
        at_one = at_one + shuffle_down(at_one, step);
        quadratic = quadratic + shuffle_down(quadratic, step);
    }
    if ((threadIdx.x & (width - 1)) == 0) {
        const Ext shared_weight = factors.bits ? factors.lanes[pos >> factors.bits] : factors.coefficients[0];
        partial.relation_one = partial.relation_one + at_one * shared_weight;
        partial.relation_quadratic = partial.relation_quadratic + quadratic * shared_weight;
    }
}

// While coefficient bits remain, every pair in a subgroup uses the same
// trace terms and scaling factors. Reduce each source's moments before
// applying its scale. Neighboring subgroups may have different term counts.
__device__ void add_trace_relation(Partial& partial, Ext witness_at_one, Ext witness_delta,
                                  size_t pair, Trace trace) {
    const size_t pos = 2 * pair;
    const size_t lane = pos >> trace.bits;
    if (lane >= trace.live_lanes) return;
    const size_t coefficient = pos & ((size_t{1} << trace.bits) - 1);
    const unsigned width = 1u << min(trace.bits - 1, 5u);
    const unsigned warp_lane = threadIdx.x % 32;
    const unsigned leader = warp_lane & ~(width - 1);
    const unsigned mask = width == 32 ? 0xffffffffu : ((1u << width) - 1) << leader;
    const uint32_t last = trace.end(lane);
    const Ext norm = trace.norm_lanes ? trace.norm_lanes[lane] : Ext{};
    const size_t end = size_t(last) + bool(norm.c0 || norm.c1);
    for (size_t j = trace.begin(lane); j < end; ++j) {
        const auto term = j < last ? trace.terms[j] : TraceTerm{trace.source_lanes, norm};
        const auto* row = trace.source(term.source_lane);
        const Ext right = row[coefficient + 1];
        Ext at_one = witness_at_one * right;
        Ext quadratic = witness_delta * (right - row[coefficient]);
        for (unsigned step = width / 2; step; step >>= 1) {
            at_one = at_one + Ext{__shfl_down_sync(mask, at_one.c0, step, width),
                                 __shfl_down_sync(mask, at_one.c1, step, width)};
            quadratic = quadratic + Ext{__shfl_down_sync(mask, quadratic.c0, step, width),
                                       __shfl_down_sync(mask, quadratic.c1, step, width)};
        }
        if (warp_lane == leader) {
            partial.relation_one = partial.relation_one + at_one * term.factor;
            partial.relation_quadratic = partial.relation_quadratic + quadratic * term.factor;
        }
    }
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

template <bool first>
__global__ void evaluate_round(Stage2Input input, const State* state, Folded source,
                               Folded destination, PairLut lut, size_t live, unsigned round,
                               const Ext* low, const Ext* high,
                               Factors factors, Trace trace, Partial* blocks) {
    const size_t index = size_t(blockIdx.x) * threads + threadIdx.x;
    const size_t pos = 2 * index;
    const Ext weight = low[threadIdx.x];
    const bool grouped_trace = factors.coefficients && !input.linear_weight && trace.present() && trace.bits > 2;
    const bool independent_linear = input.linear_weight || (trace.present() && !grouped_trace);
    Partial partial{};
    Ext witness_at_one{}, witness_delta{};
    if (pos < live) {
        if constexpr (first) {
            const auto [a, b] = read_digit_pair(input, pos);
            const auto left = linear_at(input, pos);
            const auto right = linear_at(input, pos + 1);
            partial = digit_terms(a, b, left + (grouped_trace ? Ext{} : trace.at(pos)),
                                  right + (grouped_trace ? Ext{} : trace.at(pos + 1)), weight, independent_linear);
            witness_at_one = signed_digit(b);
            witness_delta = signed_digit(b - a);
        } else {
            auto left = read_current(input, source, lut, state, round, pos);
            auto right = pos + 1 < live ? read_current(input, source, lut, state, round, pos + 1) : Values{};
            if (destination.witness) {
                destination.witness[pos] = left.witness;
                if (pos + 1 < live) destination.witness[pos + 1] = right.witness;
            }
            if (destination.linear) {
                destination.linear[pos] = left.weight;
                if (pos + 1 < live) destination.linear[pos + 1] = right.weight;
            }
            if (!grouped_trace) {
                left.weight = left.weight + trace.at(pos);
                right.weight = right.weight + trace.at(pos + 1);
            }
            partial = pair_terms(left, right, weight, independent_linear);
            witness_at_one = right.witness;
            witness_delta = right.witness - left.witness;
        }
    }
    // The topology covers only live pairs. Inactive lanes of the last warp
    // contribute zero and use zero-safe weight addresses within the domain.
    add_factored_relation(partial, witness_at_one, witness_delta, index, factors);
    if (grouped_trace) add_trace_relation(partial, witness_at_one, witness_delta, index, trace);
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

// Compression terms have their own sparse support. Process each parent once,
// with absent children implicitly zero, without creating full-sized tables.
__global__ void evaluate_sparse(Stage2Input input, SparseRound sparse, Folded current,
                                Folded source, PairLut lut, const State* state, unsigned round, Partial* blocks) {
    const unsigned i = blockIdx.x * threads + threadIdx.x;
    Partial local{};
    if (i < sparse.count) {
        const SparsePair pair = sparse.pairs[i];
        const auto left = sparse.get(pair.left);
        const auto right = sparse.get(pair.right);
        const size_t pos = size_t(pair.parent) * 2;
        const auto witness_at = [&](size_t index) {
            return current.witness ? current.at(current.witness, index) : read_witness(input, source, lut, state, round, index);
        };
        const Ext w0 = witness_at(pos), w1 = witness_at(pos + 1);
        local = sparse_terms({w0, left.linear}, {w1, right.linear}, left.binary, right.binary);
    }
    __shared__ Partial shared[threads / 32];
    const Partial sum = block_sum(local, shared);
    if (threadIdx.x == 0) blocks[blockIdx.x] = sum;
}

__global__ void fold_sparse(SparseRound sparse, const State* state, SparseWeight* output) {
    const unsigned i = blockIdx.x * threads + threadIdx.x;
    if (i >= sparse.count) return;
    const SparsePair pair = sparse.pairs[i];
    const auto left = sparse.get(pair.left);
    const auto right = sparse.get(pair.right);
    const Ext r = state->challenge;
    output[i] = {fold(left.linear, right.linear, r), fold(left.binary, right.binary, r)};
}

__global__ void reduce_blocks(const Partial* input, unsigned count, Partial* output) {
    const unsigned i = blockIdx.x * threads + threadIdx.x;
    __shared__ Partial shared[threads / 32];
    const Partial sum = block_sum(i < count ? input[i] : Partial{}, shared);
    if (threadIdx.x == 0) output[blockIdx.x] = sum;
}

__device__ void emit_round(Partial sum, Partial extra, Ext tau, unsigned round,
                            State* state, Stage2Output output) {
    // Only the first warp enters. Broadcast the six canonical proof words
    // from lane zero before overwriting the duplex rate.
    Round message{};
    Ext linear{};
    if (threadIdx.x == 0) {
        sum.relation_one = sum.relation_one + extra.relation_one;
        sum.relation_quadratic = sum.relation_quadratic + extra.relation_quadratic;
        const Coefficients poly = coefficients(sum, state->claim, state->prefix, tau);
        message = {poly.constant, poly.quadratic, poly.cubic + extra.range_quadratic};
        linear = poly.linear - extra.range_quadratic;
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
        if (round == 1) state->second_challenge = r;
        state->claim = message.constant + r * (linear + r * (message.quadratic + r * message.cubic));
        state->prefix = state->prefix * eq_coordinate(tau, r);
        output.challenges[round] = r;
    }
}

__global__ void finish_round(const Partial* blocks, unsigned count, const Partial* sparse,
                             unsigned sparse_count, const Ext* tau, unsigned round,
                             State* state, Stage2Output output) {
    __shared__ Partial shared[threads / 32];
    const unsigned i = threadIdx.x;
    const Partial sum = block_sum(i < count ? blocks[i] : Partial{}, shared);
    Partial extra{};
    if (sparse_count) {
        __syncthreads();
        extra = block_sum(i < sparse_count ? sparse[i] : Partial{}, shared);
    }
    if (i < 32) emit_round(sum, extra, tau[round], round, state, output);
}

__global__ void tail(Stage2Input input, Stage2Output output, State* state, unsigned start,
                     Folded source, PairLut lut, Factors factors, SparseRound sparse, Trace trace) {
    __shared__ Values table[tail_entries];
    __shared__ Ext binary[tail_entries];
    __shared__ Partial shared[threads / 32];
    const unsigned i = threadIdx.x;
    unsigned remaining = input.variables - start;
    unsigned size = 1u << remaining;
    if (i < size / 2) {
        table[2 * i] = read_current(input, source, lut, state, start, 2 * i);
        table[2 * i + 1] = read_current(input, source, lut, state, start, 2 * i + 1);
        table[2 * i].weight = table[2 * i].weight + factors.at(2 * i) + trace.at(2 * i);
        table[2 * i + 1].weight = table[2 * i + 1].weight + factors.at(2 * i + 1) + trace.at(2 * i + 1);
        if (sparse.count) {
            binary[2 * i] = {};
            binary[2 * i + 1] = {};
        }
    }
    __syncthreads();
    if (i < sparse.count) {
        const SparsePair pair = sparse.pairs[i];
        const auto left = sparse.get(pair.left);
        const auto right = sparse.get(pair.right);
        const unsigned pos = 2 * pair.parent;
        table[pos].weight = table[pos].weight + left.linear;
        table[pos + 1].weight = table[pos + 1].weight + right.linear;
        binary[pos] = left.binary;
        binary[pos + 1] = right.binary;
    }
    __syncthreads();

    for (unsigned round = start; round < input.variables; ++round) {
        Partial local{};
        if (i < size / 2) {
            local = pair_terms(table[2 * i], table[2 * i + 1],
                               eq_table(input.equality_point + round + 1, remaining - 1, i));
        }
        const Partial sum = block_sum(local, shared);
        Partial extra{};
        if (sparse.count) {
            __syncthreads();
            if (i < size / 2) {
                extra = sparse_terms({table[2 * i].witness, {}}, {table[2 * i + 1].witness, {}},
                                     binary[2 * i], binary[2 * i + 1]);
            }
            extra = block_sum(extra, shared);
        }
        if (i < 32) emit_round(sum, extra, input.equality_point[round], round, state, output);
        __syncthreads();
        Values folded{};
        Ext folded_binary{};
        if (i < size / 2) {
            folded = fold_values(table[2 * i], table[2 * i + 1], state->challenge);
            if (sparse.count) folded_binary = fold(binary[2 * i], binary[2 * i + 1], state->challenge);
        }
        __syncthreads();
        if (i < size / 2) {
            table[i] = folded;
            if (sparse.count) binary[i] = folded_binary;
        }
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
        const Ext eq = state->prefix + (sparse.count ? binary[0] : Ext{});
        const Ext expected = eq * (v.witness * (v.witness + one)) + v.witness * v.weight;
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
    Ext* witness[2]{};
    Ext* linear[2]{};
    Ext* pair_lut{};
    CompactPrefix prefix;
    Partial* partials[2]{};
    Ext* low{};
    Ext* high{};
    Ext* coefficients[2]{};
    Ext* lanes[2]{};
    Ext* trace_sources[2]{};
    Ext* trace_lanes[2]{};
    SparsePair* sparse_pairs{};
    SparseWeight* sparse_work[2]{};
    Partial* sparse_partials[2]{};
    std::vector<size_t> sparse_offsets;
};

void free_stage2(Stage2Plan* plan) {
    if (!plan) return;
    if (plan->graph) cudaGraphExecDestroy(plan->graph);
    for (auto* p : plan->witness) if (p) scratch_release(p);
    for (auto* p : plan->linear) if (p) scratch_release(p);
    if (plan->pair_lut) scratch_release(plan->pair_lut);
    scratch_release(plan->prefix.classes);
    scratch_release(plan->prefix.histogram_shards);
    scratch_release(plan->prefix.histogram);
    scratch_release(plan->prefix.quads);
    scratch_release(plan->prefix.moment_shards);
    for (auto* p : plan->prefix.moments) scratch_release(p);
    for (auto* p : plan->partials) if (p) scratch_release(p);
    for (auto* p : plan->coefficients) if (p) scratch_release(p);
    for (auto* p : plan->lanes) if (p) scratch_release(p);
    for (auto* p : plan->trace_sources) if (p) scratch_release(p);
    for (auto* p : plan->trace_lanes) if (p) scratch_release(p);
    for (auto* p : plan->sparse_work) if (p) scratch_release(p);
    for (auto* p : plan->sparse_partials) if (p) scratch_release(p);
    if (plan->sparse_pairs) scratch_release(plan->sparse_pairs);
    if (plan->state) scratch_release(plan->state);
    if (plan->low) scratch_release(plan->low);
    if (plan->high) scratch_release(plan->high);
    delete plan;
}

namespace {

template <typename T>
cudaError_t allocate(T*& pointer, size_t count) {
    return scratch_allocate(reinterpret_cast<void**>(&pointer), count * sizeof(T));
}

cudaError_t prepare_sparse(Stage2Plan& plan, Stage2Input input) {
    if (!input.sparse_count) return cudaSuccess;
    try {
        const unsigned rounds = input.variables > 9 ? input.variables - 9 : 0;
        std::vector<uint32_t> children(input.sparse_indices, input.sparse_indices + input.sparse_count);
        std::vector<SparsePair> pairs;
        plan.sparse_offsets.push_back(0);
        for (unsigned r = 0; r <= rounds; ++r) {
            std::vector<uint32_t> parents;
            for (uint32_t j = 0; j < children.size(); ++j) {
                const uint32_t child = children[j];
                const uint32_t parent = child >> 1;
                if (parents.empty() || parents.back() != parent) {
                    parents.push_back(parent);
                    pairs.push_back({parent, missing, missing});
                }
                auto& entry = pairs.back();
                (child & 1 ? entry.right : entry.left) = j;
            }
            plan.sparse_offsets.push_back(pairs.size());
            children.swap(parents);
        }
        cudaError_t status = allocate(plan.sparse_pairs, pairs.size());
        if (status != cudaSuccess) return status;
        status = cudaMemcpy(plan.sparse_pairs, pairs.data(), pairs.size() * sizeof(SparsePair),
                            cudaMemcpyHostToDevice);
        if (status != cudaSuccess || !rounds) return status;
        const size_t work = plan.sparse_offsets[1];
        const size_t partials = (work + threads - 1) / threads;
        if ((status = allocate(plan.sparse_work[0], work)) != cudaSuccess ||
            (status = allocate(plan.sparse_partials[0], partials)) != cudaSuccess) return status;
        if (rounds > 1) {
            status = allocate(plan.sparse_work[1], plan.sparse_offsets[2] - work);
            if (status != cudaSuccess) return status;
        }
        if (partials > threads) {
            status = allocate(plan.sparse_partials[1], (partials + threads - 1) / threads);
        }
        return status;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    } catch (const std::length_error&) {
        return cudaErrorInvalidValue;
    }
}

struct Reduction {
    const Partial* partials;
    unsigned count;
};

Reduction reduce_to_block(Partial* const* partials, unsigned count, cudaStream_t stream) {
    unsigned from = 0;
    while (count > threads) {
        const unsigned next = (count + threads - 1) / threads;
        reduce_blocks<<<next, threads, 0, stream>>>(partials[from], count, partials[1 - from]);
        count = next;
        from = 1 - from;
    }
    return {partials[from], count};
}

SparseRound sparse_at(Stage2Plan& plan, const SparseWeight* weights, unsigned round) {
    if (!weights) return {};
    const size_t offset = plan.sparse_offsets[round];
    return {plan.sparse_pairs + offset, weights,
            unsigned(plan.sparse_offsets[round + 1] - offset)};
}

// Small balanced digits stay packed through the first three challenges.
// Reduced relations may have a dense addend, so their folds retain its domain.
unsigned materialize_round(Stage2Input input) {
    return input.digit_bits <= 3 ? 3 : 1;
}

size_t active_rows(Stage2Input input, unsigned round) {
    const size_t live = std::max(input.live_digits, linear_live(input));
    return (live + (size_t{1} << round) - 1) >> round;
}

unsigned active_blocks(Stage2Input input, unsigned round) {
    return std::max(1u, unsigned((active_rows(input, round) + 2 * threads - 1) / (2 * threads)));
}

size_t blocks_for(size_t entries) {
    return (entries + threads - 1) / threads;
}

size_t prefix_range_blocks(CompactPrefix prefix, unsigned round) {
    return blocks_for(round == 2 ? prefix.histogram_count() - prefix.class_count() : prefix.class_count());
}

cudaError_t prepare_prefix(CompactPrefix& prefix, Stage2Input input) {
    if (input.linear_weight || !input.coefficients || input.digit_bits > 3 ||
        input.coefficient_bits < 3 || input.variables < 12 || !input.live_digits ||
        ((input.trace.sources || input.trace.norm_coefficients) && input.trace.coefficient_bits != input.coefficient_bits)) return cudaSuccess;
    prefix.rounds = std::min({max_prefix_rounds, input.coefficient_bits, input.variables - 9});
    prefix.digit_bits = input.digit_bits;
    prefix.coefficient_bits = input.coefficient_bits;
    prefix.octets = (input.live_digits + 7) / 8;
    // Spread large scans over more independent histograms. Keep the reset
    // and merge bounded and small scans on just the stripes they can use.
    constexpr size_t histogram_budget = size_t{64} << 20;
    const size_t bytes_per_histogram = prefix.histogram_count() * sizeof(PrefixMass);
    prefix.histograms = unsigned(std::min({size_t{64}, blocks_for(prefix.octets),
        histogram_budget / bytes_per_histogram}));
    const size_t width = size_t{1} << input.coefficient_bits;
    prefix.moment_count = width * (size_t(input.trace.source_lanes) + 1 + bool(input.trace.norm_coefficients));
    // Shard recurring coefficient addresses even when different lane terms
    // refer to the same trace row. Cap the extra accumulators by size.
    constexpr size_t shard_budget = size_t{128} << 20;
    const size_t lanes = (input.live_digits + width - 1) / width;
    prefix.shards = unsigned(std::min({size_t{32}, lanes,
        std::max(size_t{1}, shard_budget / (sizeof(PrefixMass) * prefix.moment_count))}));
    auto status = allocate(prefix.classes, 2 * prefix.octets);
    if (status == cudaSuccess) status = allocate(prefix.histogram_shards, prefix.histograms * prefix.histogram_count());
    if (status == cudaSuccess) status = allocate(prefix.histogram, prefix.histogram_count());
    if (status == cudaSuccess) status = allocate(prefix.quads, prefix.class_count() * (1 + (1u << (prefix.rounds - 2))));
    if (status == cudaSuccess) status = allocate(prefix.moment_shards, prefix.shards * prefix.moment_count);
    if (status == cudaSuccess) status = allocate(prefix.moments[0], prefix.moment_count);
    if (status == cudaSuccess) status = allocate(prefix.moments[1], prefix.moment_count / 2);
    return status;
}

cudaError_t prepare(Stage2Plan& plan, Stage2Input input) {
    cudaError_t status = prepare_sparse(plan, input);
    if (status != cudaSuccess) return status;
    status = allocate(plan.state, 1);
    const size_t size = size_t{1} << input.variables;
    if (status != cudaSuccess || size <= tail_entries) return status;
    const auto prefix_status = prepare_prefix(plan.prefix, input);
    if (prefix_status != cudaSuccess) return prefix_status;
    const unsigned blocks = active_blocks(input, 0);
    size_t partials = blocks;
    if (plan.prefix.rounds) {
        partials = std::max({partials,
            prefix_range_blocks(plan.prefix, 0) + blocks_for(plan.prefix.moment_count / 2),
            prefix_range_blocks(plan.prefix, 2) + blocks_for(plan.prefix.moment_count / 8),
            size_t(active_blocks(input, 3)) + blocks_for(plan.prefix.moment_count / 16)});
    }
    if (input.trace.sources || input.trace.norm_coefficients) {
        const auto& trace = input.trace;
        const unsigned large_rounds = input.variables - 9;
        const unsigned source_rounds = std::min(large_rounds, trace.coefficient_bits);
        const unsigned lane_rounds = large_rounds - source_rounds;
        for (unsigned i = 0; i < 2; ++i) {
            if (i < source_rounds) {
                const size_t sources = size_t(trace.source_lanes) + bool(trace.norm_coefficients);
                const size_t count = sources << (trace.coefficient_bits - i - 1);
                if ((status = allocate(plan.trace_sources[i], count)) != cudaSuccess) return status;
            }
            if (i < lane_rounds) {
                const size_t count = (size_t(trace.live_lanes) + (1u << (i + 1)) - 1) >> (i + 1);
                if ((status = allocate(plan.trace_lanes[i], count)) != cudaSuccess) return status;
            }
        }
    }
    if (input.coefficients) {
        const size_t coefficient_count = size_t{1} << input.coefficient_bits;
        const size_t lane_count = size / coefficient_count;
        for (unsigned i = 0; i < 2; ++i) {
            if (coefficient_count >> (i + 1)) {
                status = allocate(plan.coefficients[i], coefficient_count >> (i + 1));
                if (status != cudaSuccess) return status;
            }
            if (lane_count >> (i + 1)) {
                status = allocate(plan.lanes[i], lane_count >> (i + 1));
                if (status != cudaSuccess) return status;
            }
        }
    }
    if ((status = allocate(plan.low, threads)) != cudaSuccess ||
        (status = allocate(plan.high, plan.prefix.rounds ? std::max(blocks_for(plan.prefix.octets), size_t(blocks)) : blocks)) != cudaSuccess ||
        (status = allocate(plan.partials[0], partials)) != cudaSuccess) return status;
    if (partials > threads) {
        status = allocate(plan.partials[1], blocks_for(partials));
        if (status != cudaSuccess) return status;
    }
    const unsigned materialize = plan.prefix.rounds ? plan.prefix.rounds : materialize_round(input);
    if (!plan.prefix.rounds && materialize == 3 && input.variables > 9) {
        status = allocate(plan.pair_lut, 1u << (2 * input.digit_bits));
        if (status != cudaSuccess) return status;
    }
    for (unsigned i = 0; i < 2; ++i) {
        if (materialize + i + 9 < input.variables) {
            status = allocate(plan.witness[i], active_rows(input, materialize + i));
            if (status != cudaSuccess) return status;
        }
        if (input.linear_weight && 10 + i < input.variables) {
            status = allocate(plan.linear[i], active_rows(input, 1 + i));
            if (status != cudaSuccess) return status;
        }
    }
    return status;
}

cudaError_t record_relation(Stage2Plan& plan, Stage2Input input, Stage2Output output, cudaStream_t stream) {
    cudaError_t status = cudaSuccess;
    initialize<<<1, 32, 0, stream>>>(input, output, plan.state);
    unsigned round = 0;
    Folded source{};
    const auto prefix = plan.prefix;
    PairLut lut{prefix, plan.pair_lut, input.digit_bits};
    const unsigned materialize = prefix.rounds ? prefix.rounds : materialize_round(input);
    Factors factors{input.coefficients, input.lanes, input.coefficient_bits};
    Trace trace{input.trace.sources, input.trace.offsets, input.trace.terms, input.trace.live_lanes,
                input.trace.coefficient_bits, input.trace.source_lanes,
                input.trace.norm_coefficients, input.trace.norm_lanes};
    unsigned lane_folds = 0;
    const SparseWeight* sparse_weights = input.sparse_weights;
    if (prefix.rounds) {
        status = cudaMemsetAsync(prefix.histogram_shards, 0, prefix.histograms * prefix.histogram_count() * sizeof(PrefixMass), stream);
        if (status == cudaSuccess) status = cudaMemsetAsync(prefix.moment_shards, 0,
            prefix.shards * prefix.moment_count * sizeof(PrefixMass), stream);
        if (status == cudaSuccess) {
            const unsigned octet_blocks = unsigned(blocks_for(prefix.octets));
            make_eq_tables<<<blocks_for(std::max(octet_blocks, threads)), threads, 0, stream>>>(
                input.equality_point + 3, 8, input.variables - 11, plan.low, plan.high, octet_blocks);
            scan_prefix<<<octet_blocks, threads, 0, stream>>>(input, prefix, plan.low, plan.high);
            merge_prefix<<<blocks_for(std::max(size_t(prefix.histogram_count()), prefix.moment_count)), threads, 0, stream>>>(prefix);
        }
    }
    for (unsigned bits = input.variables; bits > 9 && status == cudaSuccess; --bits, ++round) {
        unsigned blocks = active_blocks(input, round);
        const bool compact = round < prefix.rounds;
        if (prefix.rounds && round >= 2 && round <= prefix.rounds) {
            const dim3 grid(unsigned(blocks_for(prefix.class_count())), 1u << (round - 2));
            make_quad_lut<<<grid, threads, 0, stream>>>(prefix, output.challenges, round);
        }
        const size_t live = active_rows(input, round);
        Folded next{round >= materialize ? plan.witness[(round - materialize) % 2] : nullptr,
                    round > 0 ? plan.linear[(round - 1) % 2] : nullptr, live};
        if (compact && round < 3) {
            blocks = unsigned(prefix_range_blocks(prefix, round));
            prefix_range<<<blocks, threads, 0, stream>>>(prefix, input.equality_point,
                output.challenges, round, plan.partials[0]);
        } else {
            const unsigned grid = unsigned(blocks_for(std::max(blocks, threads)));
            make_eq_tables<<<grid, threads, 0, stream>>>(input.equality_point + round + 1,
                8, bits - 9, plan.low, plan.high, blocks);
            if (round == 0) {
                evaluate_round<true><<<blocks, threads, 0, stream>>>(input, plan.state, source,
                    next, lut, live, round, plan.low, plan.high, factors, trace, plan.partials[0]);
            } else {
                evaluate_round<false><<<blocks, threads, 0, stream>>>(input, plan.state, source,
                    next, lut, live, round, plan.low, plan.high, compact ? Factors{} : factors,
                    compact ? Trace{} : trace, plan.partials[0]);
            }
        }
        if (compact) {
            const size_t count = prefix.moment_count >> (round + 1);
            const unsigned relation_blocks = unsigned(blocks_for(count));
            prefix_relation<<<relation_blocks, threads, 0, stream>>>(prefix.moments[round % 2],
                count, factors, trace, plan.partials[0] + blocks);
            blocks += relation_blocks;
        }

        const Reduction dense = reduce_to_block(plan.partials, blocks, stream);
        Reduction extra{};
        const SparseRound sparse = sparse_at(plan, sparse_weights, round);
        unsigned sparse_blocks = 0;
        if (sparse.count) {
            sparse_blocks = (sparse.count + threads - 1) / threads;
            evaluate_sparse<<<sparse_blocks, threads, 0, stream>>>(
                input, sparse, next, source, lut, plan.state, round, plan.sparse_partials[0]);
            extra = reduce_to_block(plan.sparse_partials, sparse_blocks, stream);
        }
        finish_round<<<1, threads, 0, stream>>>(dense.partials, dense.count, extra.partials,
                                                 extra.count, input.equality_point, round,
                                                 plan.state, output);
        if (round == 0 && lut.values) make_pair_lut<<<1, 64, 0, stream>>>(plan.pair_lut, input.digit_bits, plan.state);
        source = next;
        if (round + 1 < prefix.rounds) {
            const size_t count = prefix.moment_count >> (round + 1);
            fold_factor<<<blocks_for(count), threads, 0, stream>>>(prefix.moments[round % 2],
                prefix.moments[(round + 1) % 2], count, plan.state);
        }
        if (sparse_blocks) {
            SparseWeight* next = plan.sparse_work[round % 2];
            fold_sparse<<<sparse_blocks, threads, 0, stream>>>(sparse, plan.state, next);
            sparse_weights = next;
        }
        if (factors.coefficients) {
            if (factors.bits) {
                const size_t count = size_t{1} << --factors.bits;
                Ext* next = plan.coefficients[round % 2];
                fold_factor<<<(count + threads - 1) / threads, threads, 0, stream>>>(
                    factors.coefficients, next, count, plan.state);
                factors.coefficients = next;
            } else {
                const size_t count = size_t{1} << (bits - 1);
                Ext* next = plan.lanes[lane_folds++ % 2];
                fold_factor<<<(count + threads - 1) / threads, threads, 0, stream>>>(
                    factors.lanes, next, count, plan.state);
                factors.lanes = next;
            }
        }
        if (trace.present()) {
            if (trace.bits) {
                const size_t sources = size_t(trace.source_lanes) + bool(trace.norm_coefficients);
                const size_t count = sources << (trace.bits - 1);
                Ext* next = plan.trace_sources[round % 2];
                fold_trace_sources<<<blocks_for(count), threads, 0, stream>>>(trace, next, count, plan.state);
                --trace.bits;
                if (trace.rows) trace.rows = next;
                if (trace.norm_coefficients) trace.norm_coefficients = next + (size_t(trace.source_lanes) << trace.bits);
            } else {
                const unsigned count = unsigned((size_t(trace.live_lanes) + 1) / 2);
                Ext* next = plan.trace_lanes[(round - input.trace.coefficient_bits) % 2];
                fold_trace_lanes<<<(size_t(count) + threads - 1) / threads, threads, 0, stream>>>(trace, next, plan.state);
                trace = {next, nullptr, nullptr, count, 0};
            }
        }
    }
    if (status != cudaSuccess) return status;
    if (prefix.rounds && round == prefix.rounds) {
        const dim3 grid(unsigned(blocks_for(prefix.class_count())), 1u << (round - 2));
        make_quad_lut<<<grid, threads, 0, stream>>>(prefix, output.challenges, round);
    }
    tail<<<1, threads, 0, stream>>>(input, output, plan.state, round, source, lut, factors,
                                    sparse_at(plan, sparse_weights, round), trace);
    return cudaGetLastError();
}

}  // namespace

cudaError_t record_stage2(Stage2Plan* plan, Stage2Input input, Stage2Output output, cudaStream_t stream) {
    return record_relation(*plan, input, output, stream);
}

cudaError_t prepare_stage2(Stage2Plan** result, Stage2Input input, Stage2Output output) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    if (input.variables == 0 || input.variables > 32 || input.digit_bits == 0 ||
        input.digit_bits > 8 || input.live_digits > (size_t{1} << input.variables) ||
        (input.live_digits && !input.digits) ||
        bool(input.coefficients) != bool(input.lanes) || input.coefficient_bits > input.variables ||
        (!input.coefficients && input.coefficient_bits) || !input.equality_point ||
        !input.transcript || !input.input_claim || !input.gamma || !output.messages ||
        !output.challenges || !output.witness_evaluation || !output.output_claim ||
        !output.transcript || !output.success) return cudaErrorInvalidValue;

    if (input.linear_weight_live && (!input.linear_weight || input.linear_weight_live > (size_t{1} << input.variables))) return cudaErrorInvalidValue;
    const auto& trace = input.trace;
    if (bool(trace.norm_coefficients) != bool(trace.norm_lanes)) return cudaErrorInvalidValue;
    if (trace.sources) {
        if (!trace.offsets || !trace.terms || !trace.source_lanes ||
            trace.coefficient_bits > input.variables ||
            size_t(trace.source_lanes) + bool(trace.norm_coefficients) >
                (size_t{1} << (32 - trace.coefficient_bits))) return cudaErrorInvalidValue;
    } else if (trace.offsets || trace.terms || trace.source_lanes) return cudaErrorInvalidValue;
    if (trace.sources || trace.norm_coefficients) {
        if (!trace.live_lanes || trace.coefficient_bits > input.variables ||
            trace.live_lanes > (size_t{1} << (input.variables - trace.coefficient_bits))) return cudaErrorInvalidValue;
    } else if (trace.live_lanes || trace.coefficient_bits) return cudaErrorInvalidValue;

    if (input.sparse_count) {
        if (!input.sparse_indices || !input.sparse_weights || input.sparse_count >= missing ||
            input.sparse_count > (size_t{1} << input.variables)) return cudaErrorInvalidValue;
        for (size_t i = 0; i < input.sparse_count; ++i) {
            if (input.sparse_indices[i] >= (size_t{1} << input.variables) ||
                (i && input.sparse_indices[i - 1] >= input.sparse_indices[i])) {
                return cudaErrorInvalidValue;
            }
        }
    } else if (input.sparse_indices || input.sparse_weights) {
        return cudaErrorInvalidValue;
    }

    auto* plan = new (std::nothrow) Stage2Plan{};
    if (!plan) return cudaErrorMemoryAllocation;
    const auto status = prepare(*plan, input);
    if (status == cudaSuccess) *result = plan;
    else free_stage2(plan);
    return status;
}

cudaError_t build_stage2(Stage2Plan** result, Stage2Input input, Stage2Output output) {
    if (!result) return cudaErrorInvalidValue;
    Stage2Plan* plan = nullptr;
    auto status = prepare_stage2(&plan, input, output);
    cudaStream_t stream = nullptr;
    if (status == cudaSuccess) status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (status == cudaSuccess) status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (status == cudaSuccess) {
        status = record_stage2(plan, input, output, stream);
        cudaGraph_t graph = nullptr;
        const auto end = cudaStreamEndCapture(stream, &graph);
        if (status == cudaSuccess) status = end;
        if (status == cudaSuccess) status = cudaGraphInstantiate(&plan->graph, graph, 0);
        if (graph) cudaGraphDestroy(graph);
    }
    if (stream) cudaStreamDestroy(stream);
    if (status == cudaSuccess) *result = plan;
    else {
        if (result) *result = nullptr;
        free_stage2(plan);
    }
    return status;
}

cudaError_t launch_stage2(const Stage2Plan* plan, cudaStream_t stream) {
    return plan ? cudaGraphLaunch(plan->graph, stream) : cudaErrorInvalidValue;
}

}  // namespace akita_cuda
