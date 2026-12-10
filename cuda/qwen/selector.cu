#include "selector.cuh"

#include "duplex.cuh"
#include "proof_wire.cuh"

#include <algorithm>
#include <new>
#include <vector>

namespace qwen_cuda {
namespace {

constexpr unsigned threads = 128, max_blocks = 2048;

struct Row { Ext s, linear, eq; };
struct Partial { Ext a, b, c, d, e; };
struct State { Ext claim, booleanity; };

struct Scratch {
    Ext *eq, *low, *high, *lane_values;
    LaneSums *histogram, *buckets;
    State* state;
    Partial* partial;
    Row *rows[2];
    unsigned* invalid;
};

struct Arena {
    uint8_t* memory;
    size_t size{};
    template<class T>
    T* take(size_t n) {
        size = (size + alignof(T) - 1) & ~(size_t(alignof(T)) - 1);
        auto* out = memory ? reinterpret_cast<T*>(memory + size) : nullptr;
        size += n * sizeof(T);
        return out;
    }
};

Scratch scratch(Arena& arena, SelectorInput input) {
    const unsigned vars = input.row_variables;
    return {arena.take<Ext>(input.live), arena.take<Ext>(size_t{1} << ((vars + 1) / 2)),
        arena.take<Ext>(size_t{1} << (vars / 2)), arena.take<Ext>(20 + input.part_count),
        arena.take<LaneSums>(shout_scratch(input.live)), arena.take<LaneSums>(6 + input.part_count),
        arena.take<State>(1), arena.take<Partial>(max_blocks),
        {arena.take<Row>(vars ? (size_t{1} << (vars - 1)) : 0),
         arena.take<Row>(vars > 1 ? (size_t{1} << (vars - 2)) : 0)}, arena.take<unsigned>(1)};
}

__device__ Ext equality(const Ext* point, unsigned n, size_t index) {
    Ext w = one;
    for (unsigned i = 0; i < n; ++i, index >>= 1)
        w = w * ((index & 1) ? point[i] : one - point[i]);
    return w;
}

__device__ Ext warp_sum(Ext v) {
    for (unsigned bit = 16; bit; bit >>= 1)
        v = v + Ext{__shfl_down_sync(0xffffffffu, v.c0, bit), __shfl_down_sync(0xffffffffu, v.c1, bit)};
    return v;
}

__global__ void eq_tables(SelectorInput in, Scratch temp) {
    const unsigned lo = (in.row_variables + 1) / 2, hi = in.row_variables / 2;
    const size_t i = size_t(blockIdx.x) * threads + threadIdx.x;
    if (i < (size_t{1} << lo)) temp.low[i] = equality(in.anchor + 4, lo, i);
    if (i < (size_t{1} << hi)) temp.high[i] = equality(in.anchor + 4 + lo, hi, i);
}

__device__ Ext row_eq(SelectorInput in, Scratch temp, size_t i) {
    const unsigned lo = (in.row_variables + 1) / 2;
    return temp.low[i & ((size_t{1} << lo) - 1)] * temp.high[i >> lo];
}

__global__ void make_eq(SelectorInput in, Scratch temp) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < in.live; i += size_t(gridDim.x) * blockDim.x) {
        temp.eq[i] = row_eq(in, temp, i);
        if (in.keys[i] >= 16) atomicOr(temp.invalid, 1);
    }
}

__device__ Ext folded_lane(const Ext* lanes, const Ext* point, unsigned round, unsigned row) {
    Ext result{};
    for (unsigned j = 0; j < (1u << round); ++j)
        result = result + lanes[(row << round) + j] * equality(point, round, j);
    return result;
}

__device__ Ext range_lane(unsigned width, const Ext* point, unsigned round, unsigned row) {
    Ext result{};
    for (unsigned j = 0; j < (1u << round); ++j)
        if ((row << round) + j >= (1u << (width + 1))) result = result + equality(point, round, j);
    return result;
}

__device__ Ext digit_lane(const Ext* point, unsigned round, unsigned row) {
    Ext result{row << round, 0};
    for (unsigned b = 0; b < round; ++b) result = result + point[b] * Ext{1u << b, 0};
    return result;
}

__device__ void absorb(akita_cuda::DuplexWarp& channel, const Ext* samples, unsigned count,
                       uint8_t* proof) {
    const unsigned lane = threadIdx.x % 32;
    const auto word = lane < 2 * count ? samples[lane / 2] : Ext{};
    channel.absorb_words(lane & 1 ? word.c1 : word.c0, 2 * count);
    if (!lane) for (unsigned i = 0; i < count; ++i)
        akita_cuda::encode_extension(proof + 16 * i, samples[i]);
}

__global__ void lane_rounds(SelectorInput in, SelectorOutput out, Scratch temp) {
    const unsigned lane = threadIdx.x, key = lane & 15;
    __shared__ Ext point[4], anchor[16];
    if (lane < 16) anchor[key] = equality(in.anchor, 4, key);
    __syncwarp();
    const Ext gamma = *in.gamma, beta = *in.beta, tag = *in.range_tag;
    const Ext eq = temp.buckets[0].lane[key];
    const Ext numeric = temp.buckets[1].lane[key] + temp.buckets[2].lane[key];
    Ext root = gamma * eq + numeric * Ext{key, 0};
    for (unsigned i = 0; i < in.part_count; ++i)
        root = root + temp.buckets[6 + i].lane[key] * in.parts[i].lanes[key];
    const Ext root_sum = warp_sum(lane < 16 ? root : Ext{});
    const Ext hamming = warp_sum(lane < 16 ? gamma * eq : Ext{});
    const auto uniform = [](Ext x) {
        return Ext{akita_cuda::lane_word(x.c0, 0), akita_cuda::lane_word(x.c1, 0)};
    };
    Ext claim = uniform(root_sum);
    akita_cuda::DuplexWarp transcript(*in.transcript);
    absorb(transcript, &claim, 1, out.proof);
    if (!lane) { *out.root = claim; *out.hamming = hamming; }
    Ext mass = one;
    for (unsigned round = 0; round < 4; ++round) {
        const unsigned position = key >> round, pair = position & ~1u;
        Ext linear[2];
        for (unsigned j = 0; j < 2; ++j) {
            const unsigned i = pair + j;
            linear[j] = gamma * eq + numeric * digit_lane(point, round, i);
            for (unsigned p = 0; p < in.part_count; ++p)
                linear[j] = linear[j] + temp.buckets[6 + p].lane[key] *
                    folded_lane(in.parts[p].lanes, point, round, i);
            for (unsigned w = 0; w < 3; ++w)
                linear[j] = linear[j] + temp.buckets[3 + w].lane[key] * tag * range_lane(w, point, round, i);
        }
        const Ext lo = folded_lane(anchor, point, round, pair);
        const Ext hi = folded_lane(anchor, point, round, pair + 1);
        const unsigned samples[3]{0, 2, 3};
        RoundSamples m;
        Ext* terms[3]{&m.at_zero, &m.at_two, &m.at_three};
        for (unsigned j = 0; j < 3; ++j) {
            const Ext t{samples[j], 0};
            const Ext v = mass * (position & 1 ? t : one - t);
            const Ext z = v * (akita_cuda::fold(linear[0], linear[1], t) +
                beta * eq * akita_cuda::fold(lo, hi, t) * (v - one));
            *terms[j] = uniform(warp_sum(lane < 16 ? z : Ext{}));
        }
        const Ext frame[]{m.at_zero, m.at_two, m.at_three};
        absorb(transcript, frame, 3, out.proof + 16 + 48 * round);
        Ext r{};
        const bool valid = transcript.challenge(r);
        if (!lane) {
            point[round] = out.point[round] = r;
            *out.valid &= unsigned(valid);
        }
        __syncwarp();
        claim = evaluate(m, claim, r, true);
        mass = mass * (position & 1 ? r : one - r);
    }
    if (!lane) *temp.state = {claim, beta * folded_lane(anchor, point, 4, 0)};
    transcript.store(*in.transcript);
}

__global__ void evaluate_lanes(SelectorInput in, SelectorOutput out, Scratch temp) {
    const unsigned i = blockIdx.x * threads + threadIdx.x;
    if (i < 16) temp.lane_values[i] = equality(out.point, 4, i);
    else if (i == 16) temp.lane_values[i] = digit_lane(out.point, 4, 0);
    else if (i < 20) temp.lane_values[i] = *in.range_tag * range_lane(i - 17, out.point, 4, 0);
    else if (i - 20 < in.part_count)
        temp.lane_values[i] = folded_lane(in.parts[i - 20].lanes, out.point, 4, 0);
}

__device__ Row source(SelectorInput in, Scratch temp, size_t i) {
    if (i >= in.live) {
        const Ext eq = row_eq(in, temp, i);
        return {Ext{}, *in.gamma * eq, eq};
    }
    const unsigned key = in.keys[i];
    const Ext sel = key < 16 ? temp.lane_values[key] : Ext{};
    const Ext eq = temp.eq[i];
    Ext linear = *in.gamma * eq;
    if (i < in.digit_end[3]) {
        linear = linear + in.digit_weights[i] * temp.lane_values[16];
        for (unsigned w = 0; w < 3; ++w) if (i < in.digit_end[w]) {
            linear = linear + eq * temp.lane_values[17 + w];
            break;
        }
    } else {
        unsigned lo = 0, hi = in.part_count;
        while (lo < hi) {
            const unsigned mid = (lo + hi) / 2;
            if (i < in.parts[mid].end) hi = mid;
            else lo = mid + 1;
        }
        if (lo < in.part_count) {
            const auto p = in.parts[lo];
            linear = linear + p.weights[i - p.begin] * temp.lane_values[20 + lo];
        }
    }
    if (i >= in.address_begin && i - in.address_begin < in.address_count)
        linear = linear + in.address_weights[i - in.address_begin] * temp.lane_values[16];
    return {sel, linear, eq};
}

__global__ void row_partials(SelectorInput in, Scratch temp, const Row* from, size_t pairs) {
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ Partial groups[threads / 32];
    ProductSum a, b, c, d, e;
    for (size_t i = size_t(blockIdx.x) * threads + threadIdx.x; i < pairs; i += size_t(gridDim.x) * threads) {
        const Row x = from ? from[2 * i] : source(in, temp, 2 * i);
        const Row y = from ? from[2 * i + 1] : source(in, temp, 2 * i + 1);
        const Ext s = y.s - x.s, eq = y.eq - x.eq, square = s * s;
        a.add(x.s, x.linear);
        b.add(s, y.linear - x.linear);
        c.add(x.eq, x.s * (x.s - one));
        d.add(x.eq, square);
        d.add(eq, s * (x.s + x.s - one));
        e.add(eq, square);
    }
    const Partial r{warp_sum(a.value()), warp_sum(b.value()), warp_sum(c.value()),
                    warp_sum(d.value()), warp_sum(e.value())};
    if (!lane) groups[warp] = r;
    __syncthreads();
    if (warp) return;
    const Partial part = lane < threads / 32 ? groups[lane] : Partial{};
    const Partial result{warp_sum(part.a), warp_sum(part.b), warp_sum(part.c),
                         warp_sum(part.d), warp_sum(part.e)};
    if (!lane) temp.partial[blockIdx.x] = result;
}

__global__ void row_round(SelectorInput in, SelectorOutput out, Scratch temp, unsigned blocks, unsigned round) {
    const unsigned lane = threadIdx.x;
    Partial sum{};
    for (unsigned i = lane; i < blocks; i += 32) {
        const auto p = temp.partial[i];
        sum = {sum.a + p.a, sum.b + p.b, sum.c + p.c, sum.d + p.d, sum.e + p.e};
    }
    const auto uniform = [](Ext x) {
        x = warp_sum(x);
        return Ext{akita_cuda::lane_word(x.c0, 0), akita_cuda::lane_word(x.c1, 0)};
    };
    const auto w = temp.state->booleanity, previous = temp.state->claim;
    const Ext g0 = uniform(sum.a) + w * uniform(sum.c), g1 = previous - g0;
    const Ext c2 = uniform(sum.b) + w * uniform(sum.d), c3 = w * uniform(sum.e);
    const RoundSamples m{g0, g1 + g1 - g0 + c2 + c2 + Ext{6, 0} * c3,
        Ext{3, 0} * g1 - g0 - g0 + Ext{6, 0} * c2 + Ext{24, 0} * c3};
    const Ext frame[]{m.at_zero, m.at_two, m.at_three};
    akita_cuda::DuplexWarp channel(*in.transcript);
    absorb(channel, frame, 3, out.proof + 16 + 48 * round);
    Ext r{};
    const bool valid = channel.challenge(r);
    channel.store(*in.transcript);
    if (!lane) {
        temp.state->claim = evaluate(m, previous, r, true);
        out.point[round] = r;
        *out.valid &= unsigned(valid);
    }
}

__global__ void fold_rows(SelectorInput in, SelectorOutput out, Scratch temp, const Row* from,
                          Row* to, size_t pairs, unsigned round) {
    const Ext r = out.point[round];
    for (size_t i = size_t(blockIdx.x) * threads + threadIdx.x; i < pairs; i += size_t(gridDim.x) * threads) {
        const Row a = from ? from[2 * i] : source(in, temp, 2 * i);
        const Row b = from ? from[2 * i + 1] : source(in, temp, 2 * i + 1);
        to[i] = {akita_cuda::fold(a.s, b.s, r), akita_cuda::fold(a.linear, b.linear, r),
                 akita_cuda::fold(a.eq, b.eq, r)};
    }
}

__global__ void finish(SelectorInput in, SelectorOutput out, Scratch temp, const Row* row) {
    const auto value = row ? *row : source(in, temp, 0);
    akita_cuda::DuplexWarp channel(*in.transcript);
    absorb(channel, &value.s, 1, out.proof + 16 + 48 * (4 + in.row_variables));
    channel.store(*in.transcript);
    if (!threadIdx.x) {
        *out.value = value.s;
        const Ext expect = value.s * (value.linear + temp.state->booleanity * value.eq * (value.s - one));
        *out.valid &= unsigned(is_zero(expect - temp.state->claim)) & unsigned(!*temp.invalid);
    }
}

bool supported(SelectorInput in) {
    return in.row_variables <= 30 && in.live && in.live <= (size_t{1} << in.row_variables) &&
        in.address_begin <= in.live && in.address_count <= in.live - in.address_begin &&
        std::is_sorted(in.digit_end, in.digit_end + 4) && in.digit_end[3] <= in.live;
}

} // namespace

struct SelectorPlan {
    SelectorInput input;
    SelectorOutput output;
    Scratch temporary;
    std::vector<SelectorPart> parts;
    SelectorPart* device_parts{};

    ~SelectorPlan() { if (device_parts) cudaFree(device_parts); }
};

size_t selector_workspace_bytes(SelectorInput input) {
    if (!supported(input)) return 0;
    Arena arena{};
    scratch(arena, input);
    return arena.size;
}

size_t selector_proof_bytes(unsigned vars) {
    return vars <= 30 ? 32 + 48ull * (vars + 4) : 0;
}

cudaError_t prepare_selector(SelectorPlan** out, SelectorInput input, SelectorOutput output,
                            void* workspace, size_t bytes) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    const auto need = selector_workspace_bytes(input);
    if (!need || !workspace || uintptr_t(workspace) % alignof(Ext) || bytes < need ||
        !input.keys || !input.anchor || !input.gamma || !input.beta || !input.range_tag ||
        (input.digit_end[3] && !input.digit_weights) || (input.address_count && !input.address_weights) ||
        (input.part_count && !input.parts) || !input.transcript || !output.proof || !output.point ||
        !output.value || !output.root || !output.hamming || !output.valid) return cudaErrorInvalidValue;
    size_t start = input.digit_end[3];
    for (unsigned i = 0; i < input.part_count; ++i) {
        const auto& p = input.parts[i];
        if (p.begin != start || p.end <= p.begin || p.end > input.live || !p.weights || !p.lanes)
            return cudaErrorInvalidValue;
        start = p.end;
    }
    if (start != input.live) return cudaErrorInvalidValue;
    Arena arena{static_cast<uint8_t*>(workspace)};
    auto* plan = new (std::nothrow) SelectorPlan{input, output, scratch(arena, input), {}, nullptr};
    if (!plan) return cudaErrorMemoryAllocation;
    auto status = cudaSuccess;
    try {
        if (input.part_count) {
            plan->parts.assign(input.parts, input.parts + input.part_count);
            const size_t length = input.part_count * sizeof(SelectorPart);
            status = cudaMalloc(&plan->device_parts, length);
            if (status == cudaSuccess)
                status = cudaMemcpy(plan->device_parts, input.parts, length, cudaMemcpyHostToDevice);
        }
    } catch (const std::bad_alloc&) {
        status = cudaErrorMemoryAllocation;
    }
    if (status == cudaSuccess) {
        plan->input.parts = plan->device_parts;
        *out = plan;
    } else delete plan;
    return status;
}

cudaError_t record_selector(const SelectorPlan* plan, cudaStream_t stream) {
    if (!plan) return cudaErrorInvalidValue;
    const auto& in = plan->input;
    const auto& out = plan->output;
    auto temp = plan->temporary;
    auto status = cudaMemsetAsync(temp.invalid, 0, sizeof(unsigned), stream);
    if (status != cudaSuccess) return status;
    const auto blocks = [](size_t n) { return unsigned(std::min<size_t>((n + threads - 1) / threads, max_blocks)); };
    eq_tables<<<((size_t{1} << ((in.row_variables + 1) / 2)) + threads - 1) / threads, threads, 0, stream>>>(in, temp);
    make_eq<<<blocks(in.live), threads, 0, stream>>>(in, temp);
    const auto bucket = [&](size_t begin, size_t count, const Ext* weights, unsigned result) {
        if (status == cudaSuccess)
            status = record_lane_sums(in.keys + begin, weights, count, temp.histogram, temp.buckets + result, temp.invalid, stream);
    };
    bucket(0, in.live, temp.eq, 0);
    bucket(0, in.digit_end[3], in.digit_weights, 1);
    bucket(in.address_begin, in.address_count, in.address_weights, 2);
    for (unsigned w = 0; w < 3; ++w) {
        const size_t begin = w ? in.digit_end[w - 1] : 0;
        bucket(begin, in.digit_end[w] - begin, temp.eq + begin, 3 + w);
    }
    for (unsigned p = 0; p < in.part_count; ++p) {
        const auto& part = plan->parts[p];
        bucket(part.begin, part.end - part.begin, part.weights, 6 + p);
    }
    if (status != cudaSuccess) return status;
    lane_rounds<<<1, 32, 0, stream>>>(in, out, temp);
    evaluate_lanes<<<(20 + in.part_count + threads - 1) / threads, threads, 0, stream>>>(in, out, temp);
    const Row* from = nullptr;
    for (unsigned i = 0; i < in.row_variables; ++i) {
        const size_t pairs = size_t{1} << (in.row_variables - i - 1);
        const unsigned grid = blocks(pairs), round = i + 4;
        row_partials<<<grid, threads, 0, stream>>>(in, temp, from, pairs);
        row_round<<<1, 32, 0, stream>>>(in, out, temp, grid, round);
        auto* to = temp.rows[i & 1];
        fold_rows<<<grid, threads, 0, stream>>>(in, out, temp, from, to, pairs, round);
        from = to;
    }
    finish<<<1, 32, 0, stream>>>(in, out, temp, from);
    return cudaPeekAtLastError();
}

void free_selector(SelectorPlan* plan) { delete plan; }

} // namespace qwen_cuda
