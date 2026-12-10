#include "product.cuh"

#include "duplex.cuh"
#include "proof_wire.cuh"

#include <algorithm>
#include <array>
#include <new>
#include <vector>

namespace qwen_cuda {
namespace {

constexpr unsigned threads = 128;

bool supported(ProductShape s) {
    return s.variables <= 32 && s.unweighted <= s.variables &&
           s.columns && s.columns <= 65535 && s.terms;
}

struct Arena {
    uint8_t* data;
    size_t used{};

    template<class T>
    T* take(size_t n) {
        if (!n) return nullptr;
        used = (used + alignof(T) - 1) & ~(size_t(alignof(T)) - 1);
        auto* pointer = data ? reinterpret_cast<T*>(data + used) : nullptr;
        used += n * sizeof(T);
        return pointer;
    }
};

struct Round {
    RoundInput input;
    RoundOutput output;
    const Column* next;
    const Ext* equality;
    Ext* low;
    Ext* high;
    unsigned low_bits, high_bits;
};

struct Scratch {
    RoundSums* sums;
    Ext *low, *high, *edges, *scale;
    RoundSamples* samples;
    Ext *fields[2];
};

Scratch reserve(Arena& arena, ProductShape shape, size_t nonconstant) {
    const unsigned eq = shape.variables - shape.unweighted;
    const unsigned rest = eq && !shape.unweighted ? eq - 1 : eq;
    const size_t low = size_t{1} << ((rest + 1) / 2);
    const size_t high = size_t{1} << (rest / 2);
    const unsigned rounds = shape.variables;
    return {arena.take<RoundSums>(4096), arena.take<Ext>(low), arena.take<Ext>(high),
        arena.take<Ext>(2), arena.take<Ext>(1), arena.take<RoundSamples>(1),
        {arena.take<Ext>(rounds ? nonconstant << (rounds - 1) : 0),
         arena.take<Ext>(rounds > 1 ? nonconstant << (rounds - 2) : 0)}};
}

size_t varying(ProductShape s, const Column* columns) {
    return std::count_if(columns, columns + s.columns, [](Column c) { return c.varying(); });
}

__device__ Ext eq_on_bits(const Ext* point, unsigned bits, size_t j) {
    Ext weight = one;
    for (unsigned i = 0; i < bits; ++i, j >>= 1)
        weight = weight * ((j & 1) ? point[i] : one - point[i]);
    return weight;
}

__global__ void round_weights(Round round, Ext* edges, Ext* scale, Ext* claim, const Ext* initial,
                              const Ext* last, const Ext* bound) {
    const size_t i = size_t(blockIdx.x) * threads + threadIdx.x;
    if (!i) {
        if (initial) {
            *scale = one;
            *claim = *initial;
        } else if (bound) {
            const Ext b = *bound, r = *last;
            *scale = *scale * (r * b + (one - r) * (one - b));
        }
        const Ext right = round.output.cubic ? *scale * *round.equality : one;
        edges[0] = round.output.cubic ? *scale - right : one;
        edges[1] = right;
    }
    const auto* eq = round.equality;
    if (round.output.cubic) ++eq;
    if (i < round.input.low_count) round.low[i] = eq_on_bits(eq, round.low_bits, i);
    if (i < round.input.high_count)
        round.high[i] = eq_on_bits(round.low_bits ? eq + round.low_bits : eq, round.high_bits, i);
}

__global__ void fold_columns(const Column* current, const Column* next, const Ext* r, size_t n) {
    const Column from = current[blockIdx.y];
    const auto* dst = next[blockIdx.y].extension;
    if (!dst) return;
    for (size_t i = size_t(blockIdx.x) * threads + threadIdx.x; i < n; i += size_t(gridDim.x) * threads)
        const_cast<Ext*>(dst)[i] = akita_cuda::fold(from.at(2 * i), from.at(2 * i + 1), *r);
}

__global__ void terminal(const Column* columns, unsigned count, ProductOutput out,
                         uint8_t* encoded, akita_cuda::Duplex* transcript) {
    akita_cuda::DuplexWarp state(*transcript);
    const unsigned lane = threadIdx.x;
    for (unsigned begin = 0; begin < count; begin += 16) {
        const unsigned take = min(16u, count - begin);
        uint64_t word = 0;
        if (lane < 2 * take) {
            const unsigned i = begin + lane / 2;
            const Ext value = columns[i].at(0);
            if (!(lane & 1)) {
                out.terminal[i] = value;
                if (out.bind_terminal) akita_cuda::encode_extension(encoded + size_t(i) * 16, value);
            }
            word = lane & 1 ? value.c1 : value.c0;
        }
        if (out.bind_terminal) state.absorb_words(word, 2 * take);
    }
    state.store(*transcript);
}

__global__ void copy_claim(Ext* out, const Ext* in) { *out = *in; }

} // namespace

struct ProductPlan {
    std::vector<Round> rounds;
    ProductShape shape;
    ProductInput input;
    ProductOutput output;
    Scratch scratch;
    Column* descriptors{};
    const Column* terminal_columns{};
    uint8_t* terminal_frame{};

    ~ProductPlan() { if (descriptors) cudaFree(descriptors); }
};

size_t product_workspace_bytes(ProductShape shape, const Column* columns) {
    if (!supported(shape) || !columns) return 0;
    Arena arena{};
    reserve(arena, shape, varying(shape, columns));
    return arena.used;
}

size_t product_proof_bytes(ProductShape shape) {
    return supported(shape) ? 16ull * (3 * shape.variables - shape.unweighted + shape.columns) : 0;
}

cudaError_t prepare_product(ProductPlan** out, ProductShape shape, ProductInput input,
                            ProductOutput output, void* workspace, size_t workspace_bytes) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (!supported(shape) || !input.columns || !input.terms || !input.claim || !input.transcript ||
        ((shape.variables > shape.unweighted) && !input.equality) ||
        !output.proof || (shape.variables && !output.point) || !output.terminal || !output.claim ||
        !output.valid || !workspace || uintptr_t(workspace) % alignof(Ext) ||
        workspace_bytes < product_workspace_bytes(shape, input.columns)) return cudaErrorInvalidValue;

    auto* plan = new (std::nothrow) ProductPlan;
    if (!plan) return cudaErrorMemoryAllocation;
    cudaError_t status = cudaSuccess;
    try {
        plan->shape = shape;
        plan->input = input;
        plan->output = output;
        Arena arena{static_cast<uint8_t*>(workspace)};
        plan->scratch = reserve(arena, shape, varying(shape, input.columns));
        auto& tmp = plan->scratch;
        const size_t n = shape.columns, r = shape.variables;
        std::vector<Column> descriptors(n * (r + 1));
        std::copy_n(input.columns, n, descriptors.begin());
        status = cudaMalloc(&plan->descriptors, descriptors.size() * sizeof(Column));
        if (status == cudaSuccess) {
            auto* encoded = output.proof;
            for (unsigned i = 0; i < r; ++i) {
                const bool weighted = i >= shape.unweighted;
                const unsigned eq_index = weighted ? i - shape.unweighted : 0;
                const unsigned remaining = r - shape.unweighted - eq_index - unsigned(weighted);
                const unsigned low_bits = (remaining + 1) / 2, high_bits = remaining / 2;
                const size_t next_size = size_t{1} << (r - i - 1);
                const size_t low_count = size_t{1} << low_bits, high_count = size_t{1} << high_bits;
                const auto* current = plan->descriptors + i * n;
                const auto* next = current + n;
                size_t slot = 0;
                for (size_t j = 0; j < n; ++j) {
                    const auto c = descriptors[i * n + j];
                    descriptors[(i + 1) * n + j] = (c.varying()) ?
                        Column{nullptr, tmp.fields[i & 1] + slot++ * next_size, {}} : c;
                }
                plan->rounds.push_back({
                    {current, input.terms, tmp.low, tmp.high, tmp.edges, tmp.edges + 1, output.claim,
                     low_count, high_count, next_size / (low_count * high_count), shape.terms},
                    {tmp.samples, input.transcript, encoded, output.point + i, output.claim, output.valid, weighted},
                    next, input.equality ? input.equality + eq_index : nullptr,
                    tmp.low, tmp.high, low_bits, high_bits});
                encoded += weighted ? 48 : 32;
            }
            plan->terminal_columns = plan->descriptors + r * n;
            plan->terminal_frame = encoded;
            status = cudaMemcpy(plan->descriptors, descriptors.data(), descriptors.size() * sizeof(Column),
                                cudaMemcpyHostToDevice);
        }
    } catch (const std::bad_alloc&) {
        status = cudaErrorMemoryAllocation;
    }
    if (status == cudaSuccess) *out = plan;
    else delete plan;
    return status;
}

cudaError_t record_product(const ProductPlan* plan, cudaStream_t stream) {
    if (!plan) return cudaErrorInvalidValue;
    const auto& p = *plan;
    if (p.rounds.empty()) copy_claim<<<1, 1, 0, stream>>>(p.output.claim, p.input.claim);
    for (unsigned i = 0; i < p.rounds.size(); ++i) {
        const auto& round = p.rounds[i];
        const size_t pairs = size_t{1} << (p.shape.variables - 1 - i);
        const unsigned grid = unsigned((round.input.low_count + threads - 1) / threads);
        round_weights<<<grid, threads, 0, stream>>>(round, p.scratch.edges, p.scratch.scale,
            p.output.claim, i ? nullptr : p.input.claim, i ? p.output.point + i - 1 : nullptr,
            i > p.shape.unweighted ? round.equality - 1 : nullptr);
        const auto status = record_round(round.input, p.scratch.sums, round.output, stream);
        if (status != cudaSuccess) return status;
        const unsigned fold_grid = unsigned(std::min<size_t>((pairs + threads - 1) / threads, 4096));
        fold_columns<<<dim3(fold_grid, p.shape.columns), threads, 0, stream>>>(round.input.columns,
            round.next, round.output.challenge, pairs);
    }
    terminal<<<1, 32, 0, stream>>>(p.terminal_columns, p.shape.columns, p.output,
                                   p.terminal_frame, p.input.transcript);
    return cudaPeekAtLastError();
}

void free_product(ProductPlan* plan) { delete plan; }

} // namespace qwen_cuda
