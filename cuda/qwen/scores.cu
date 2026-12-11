#include "scores.cuh"

#include <algorithm>

namespace qwen_cuda {
namespace {

constexpr unsigned threads = 128;

unsigned log_size(unsigned n) {
    unsigned bits = 0;
    for (unsigned v = n - 1; v; v >>= 1) ++bits;
    return bits;
}

__host__ __device__ unsigned level_tiles(unsigned n, unsigned half) {
    return n / (2 * half) + unsigned(n % (2 * half) > half);
}

unsigned tile_count(unsigned n) {
    unsigned count = n;
    for (unsigned half = 1; half < n; half *= 2) count += level_tiles(n, half);
    return count;
}

struct Tile { unsigned q_begin, q_end, k_begin, k_end; };

__device__ Tile tile(unsigned n, unsigned i) {
    if (i < n) return {i, i + 1, i, i + 1};
    i -= n;
    unsigned half = 1;
    while (i >= level_tiles(n, half)) {
        i -= level_tiles(n, half);
        half *= 2;
    }
    const unsigned start = 2 * half * i, middle = start + half;
    return {middle, min(middle + half, n), start, middle};
}

__device__ Ext equality(const Ext* point, unsigned bits, unsigned index) {
    Ext result{1, 0};
    for (unsigned j = 0; j < bits; ++j, index >>= 1)
        result = result * (index & 1 ? point[j] : Ext{1, 0} - point[j]);
    return result;
}

struct Storage {
    Ext *q_basis, *k_basis, *q, *k;
    ProductColumn* columns;
    ProductTerm* term;
    void* product;
};

struct Arena {
    uint8_t* ptr;
    size_t bytes{};
    template<class T> T* take(size_t count) {
        bytes = (bytes + alignof(T) - 1) & ~(alignof(T) - 1);
        auto* p = ptr ? reinterpret_cast<T*>(ptr + bytes) : nullptr;
        bytes += count * sizeof(T);
        return p;
    }
};

ProductInput contraction(ScoreBatch in, Storage s) {
    const unsigned bits = log_size(in.width) + log_size(tile_count(in.tokens));
    return {s.columns, s.term, 2 * in.count, in.count, bits, bits, nullptr, in.claim, in.transcript};
}

Storage storage(ScoreBatch in, Arena& a) {
    const unsigned tiles = tile_count(in.tokens), channels = 1u << log_size(in.width);
    const size_t n = size_t(tiles) * channels;
    Storage s{a.take<Ext>(size_t(in.count) * in.tokens), a.take<Ext>(size_t(in.count) * in.tokens),
        a.take<Ext>(in.count * n), a.take<Ext>(in.count * n),
        a.take<ProductColumn>(2 * in.count), a.take<ProductTerm>(in.count), nullptr};
    a.take<Ext>(0);
    s.product = a.take<uint8_t>(product_workspace_bytes(contraction(in, s)));
    return s;
}

bool supported(ScoreBatch in) {
    return in.count && in.count <= 65535 && in.tokens && in.tokens <= 65535 && in.width && in.width <= 1024 &&
        in.query_stride >= in.width && in.key_stride >= in.width;
}

__global__ void basis(ScoreBatch in, Storage s, unsigned bits, size_t columns) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned h = blockIdx.y;
    const auto head = in.heads[h];
    const size_t offset = size_t(h) * in.tokens;
    if (i < in.tokens) {
        s.q_basis[offset + i] = equality(head.query_point, bits, i);
        s.k_basis[offset + i] = equality(head.key_point, bits, i);
    }
    if (!i) {
        s.columns[2 * h] = {nullptr, s.q + h * columns, columns};
        s.columns[2 * h + 1] = {nullptr, s.k + h * columns, columns};
        s.term[h] = {in.mixing + h, 2 * h, 2 * h + 1};
    }
}

__device__ Ext project(const int32_t* tensor, unsigned stride, unsigned begin, unsigned end,
                       unsigned c, const Ext* weight) {
    akita_cuda::DotProduct real{}, imag{};
    for (unsigned row = begin; row < end; ++row) {
        const auto v = akita_cuda::signed_digit(tensor[size_t(row) * stride + c]).c0;
        const auto w = weight[row];
        real.accumulate(w.c0, v);
        imag.accumulate(w.c1, v);
    }
    return {real.value(), imag.value()};
}

__global__ void operands(ScoreBatch in, Storage s, unsigned channels) {
    const unsigned id = blockIdx.x, h = blockIdx.y;
    const auto t = tile(in.tokens, id);
    const auto head = in.heads[h];
    const size_t base = (size_t(h) * gridDim.x + id) * channels;
    const size_t offset = size_t(h) * in.tokens;
    for (unsigned c = threadIdx.x; c < channels; c += threads) {
        s.q[base + c] = c < in.width ? project(head.query, in.query_stride, t.q_begin, t.q_end, c, s.q_basis + offset) : Ext{};
        s.k[base + c] = c < in.width ? project(head.key, in.key_stride, t.k_begin, t.k_end, c, s.k_basis + offset) : Ext{};
    }
}

__global__ void terminal_basis(ScoreBatch in, ScoreBatchOutput out, Storage s,
                               unsigned channel_bits, unsigned tile_bits) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned h = blockIdx.y;
    const auto head = in.heads[h];
    const size_t offset = size_t(h) * in.tokens;
    if (!h && i < in.width) out.channel_weights[i] = equality(out.point, channel_bits, i);
    if (i >= in.tokens) return;
    const Ext* point = out.point + channel_bits;
    const Ext diagonal = equality(point, tile_bits, i);
    Ext q = diagonal, k = diagonal;
    unsigned base = in.tokens;
    for (unsigned half = 1; half < in.tokens; half *= 2) {
        const unsigned interval = i / (2 * half);
        if ((2 * interval + 1) * half < in.tokens) {
            const Ext weight = equality(point, tile_bits, base + interval);
            if (i & half) q = q + weight;
            else k = k + weight;
        }
        base += level_tiles(in.tokens, half);
    }
    head.query_weights[i] = s.q_basis[offset + i] * q;
    head.key_weights[i] = s.k_basis[offset + i] * k;
}

} // namespace

size_t score_batch_workspace_bytes(ScoreBatch in) {
    if (!supported(in)) return 0;
    Arena a{nullptr};
    storage(in, a);
    return a.bytes;
}

cudaError_t record_score_batch(ScoreBatch in, ScoreBatchOutput out, void* memory,
                              size_t bytes, cudaStream_t stream) {
    const size_t need = score_batch_workspace_bytes(in);
    if (!need || !memory || uintptr_t(memory) % alignof(Ext) || bytes < need ||
        !in.heads || !in.mixing || !in.claim || !in.transcript || !out.proof || !out.point ||
        !out.terminal || !out.channel_weights || !out.valid)
        return cudaErrorInvalidValue;
    Arena a{static_cast<uint8_t*>(memory)};
    const auto s = storage(in, a);
    const unsigned tiles = tile_count(in.tokens), columns = 1u << log_size(in.width);
    basis<<<dim3((in.tokens + threads - 1) / threads, in.count), threads, 0, stream>>>(in, s, log_size(in.tokens), size_t(tiles) * columns);
    operands<<<dim3(tiles, in.count), threads, 0, stream>>>(in, s, columns);
    const auto product = contraction(in, s);
    const auto status = record_product(product, {out.proof, out.point, out.terminal, out.valid},
        s.product, product_workspace_bytes(product), stream);
    if (status != cudaSuccess) return status;
    const unsigned count = std::max(in.tokens, in.width);
    terminal_basis<<<dim3((count + threads - 1) / threads, in.count), threads, 0, stream>>>(in, out, s,
        log_size(in.width), log_size(tiles));
    return cudaPeekAtLastError();
}

} // namespace qwen_cuda
