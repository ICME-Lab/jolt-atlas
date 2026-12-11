#include "attention-proof.cuh"
#include "proof_wire.cuh"

namespace qwen_cuda {
namespace {

constexpr unsigned threads = 128, query_rows = 256;

unsigned log_size(unsigned n) {
    unsigned bits = 0;
    for (unsigned v = n - 1; v; v >>= 1) ++bits;
    return bits;
}

bool supported(AttentionClaim in) {
    return in.tokens && in.tokens <= 65535 && in.width && in.width <= 1024 &&
        in.value_stride >= in.width && in.chunks && in.chunks <= (in.quotient_lookup ? 5u : 4u) &&
        in.entries > 1 && in.entries <= (1u << (4 * in.chunks));
}

struct Totals { Ext numerator, denominator, live; };

struct Scratch {
    Ext *row_weight, *channel_weight, *left, *right, *exponent_tiles, *root, *gamma, *terminal, *final_claim;
    Totals* partial;
    ProductColumn* columns;
    ProductTerm* term;
    void* work;
};

struct Arena {
    uint8_t* address;
    size_t bytes{};
    template<class T> T* take(size_t count) {
        bytes = (bytes + alignof(T) - 1) & ~(alignof(T) - 1);
        T* ptr = address ? reinterpret_cast<T*>(address + bytes) : nullptr;
        bytes += sizeof(T) * count;
        return ptr;
    }
};

ProductInput contraction(AttentionClaim in, Scratch s) {
    const unsigned bits = log_size(in.tokens);
    return {s.columns, s.term, 2, 1, bits, bits, nullptr, s.root, in.transcript};
}

Scratch scratch(Arena& a, AttentionClaim in) {
    const size_t rows = size_t{1} << log_size(in.tokens);
    const size_t cols = size_t{1} << log_size(in.width);
    auto s = Scratch{a.take<Ext>(rows), a.take<Ext>(cols), a.take<Ext>(rows), a.take<Ext>(rows),
        a.take<Ext>(size_t(in.tokens) * ((in.tokens + query_rows - 1) / query_rows)), a.take<Ext>(1), a.take<Ext>(1), a.take<Ext>(2), a.take<Ext>(1),
        a.take<Totals>((in.tokens + threads - 1) / threads),
        a.take<ProductColumn>(2), a.take<ProductTerm>(1), nullptr};
    a.take<Ext>(0);
    s.work = a.take<uint8_t>(product_workspace_bytes(contraction(in, s)));
    return s;
}

__device__ Ext eq(const Ext* point, unsigned bits, size_t i) {
    Ext result{1, 0};
    for (unsigned j = 0; j < bits; ++j, i >>= 1)
        result = result * (i & 1 ? point[j] : Ext{1, 0} - point[j]);
    return result;
}

__device__ Ext warp(Ext value) {
    for (unsigned i = 16; i; i /= 2)
        value = value + Ext{__shfl_xor_sync(0xffffffff, value.c0, i),
                            __shfl_xor_sync(0xffffffff, value.c1, i)};
    return value;
}

__global__ void weights(AttentionClaim in, Scratch s, unsigned row_bits, unsigned column_bits) {
    const unsigned at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at < in.tokens) s.row_weight[at] = eq(in.anchor + column_bits, row_bits, at);
    if (at < in.width) s.channel_weight[at] = eq(in.anchor, column_bits, at);
}

__global__ void values(AttentionClaim in, Scratch s) {
    const unsigned row = blockIdx.x, lane = threadIdx.x;
    akita_cuda::DotProduct a{}, b{};
    for (unsigned c = lane; c < in.width; c += 32) {
        const auto v = akita_cuda::signed_digit(in.value[size_t(row) * in.value_stride + c]).c0;
        const Ext w = s.channel_weight[c];
        a.accumulate(w.c0, v);
        b.accumulate(w.c1, v);
    }
    const Ext value = warp({a.value(), b.value()});
    if (!lane) s.right[row] = value;
}

__global__ void exponents(AttentionClaim in, AttentionClaimOutput out, Scratch s) {
    const unsigned key = blockIdx.x * blockDim.x + threadIdx.x;
    if (key >= in.tokens || blockIdx.y < key / query_rows) return;
    akita_cuda::DotProduct a{}, b{};
    const unsigned first = max(key, blockIdx.y * query_rows);
    const unsigned last = min(in.tokens, (blockIdx.y + 1) * query_rows);
    for (unsigned row = first; row < last; ++row) {
        const unsigned rank = in.window.rank(row, key);
        if (rank == unsigned(-1)) continue;
        const size_t offset = in.window.pairs(row) + rank;
        unsigned address = 0;
        bool valid = true;
        for (unsigned c = 0; c < in.chunks; ++c) {
            const unsigned digit = in.exponent_digit[c][offset];
            valid &= digit < 16;
            address |= (digit & 15) << (4 * c);
        }
        if (!valid || (address >= in.entries && !in.quotient_lookup)) {
            atomicAnd(out.valid, 0u);
            continue;
        }
        const auto v = akita_cuda::signed_digit(in.exponent[min(address, in.entries - 1)]).c0;
        const Ext w = s.row_weight[row];
        a.accumulate(w.c0, v);
        b.accumulate(w.c1, v);
    }
    s.exponent_tiles[size_t(blockIdx.y) * in.tokens + key] = {a.value(), b.value()};
}

__global__ void merge_exponents(AttentionClaim in, Scratch s, unsigned tiles) {
    const unsigned key = blockIdx.x * blockDim.x + threadIdx.x;
    if (key >= in.tokens) return;
    Ext sum{};
    for (unsigned i = key / query_rows; i < tiles; ++i)
        sum = sum + s.exponent_tiles[size_t(i) * in.tokens + key];
    s.left[key] = sum;
}

__device__ Totals warp_totals(Totals value) {
    return {warp(value.numerator), warp(value.denominator), warp(value.live)};
}

__global__ void partials(AttentionClaim in, Scratch s) {
    __shared__ Totals local[threads / 32];
    const unsigned at = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned lane = threadIdx.x % 32;
    Totals value{};
    if (at < in.tokens) {
        const Ext left = s.left[at];
        value = {left * s.right[at], left, s.row_weight[at]};
    }
    value = warp_totals(value);
    if (!lane) local[threadIdx.x / 32] = value;
    __syncthreads();
    value = warp_totals(lane < threads / 32 ? local[lane] : Totals{});
    if (!threadIdx.x) s.partial[blockIdx.x] = value;
}

__global__ void start(AttentionClaim in, AttentionClaimOutput out, Scratch s, unsigned count) {
    Totals total{};
    const unsigned lane = threadIdx.x;
    for (unsigned i = lane; i < count; i += 32) {
        const auto value = s.partial[i];
        total = {total.numerator + value.numerator, total.denominator + value.denominator, total.live + value.live};
    }
    total = warp_totals(total);
    const Ext v = lane < 2 ? total.numerator : lane < 4 ? total.denominator : Ext{};
    akita_cuda::DuplexWarp channel(*in.transcript);
    channel.absorb_words(lane & 1 ? v.c1 : v.c0, 4);
    if (!lane) {
        akita_cuda::encode_extension(out.proof, total.numerator);
        akita_cuda::encode_extension(out.proof + 16, total.denominator);
    }
    Ext gamma{};
    const bool valid = channel.challenge(gamma);
    if (!lane) {
        *s.gamma = gamma;
        *s.root = total.numerator + gamma * total.denominator;
        *out.numerator = total.numerator;
        *out.denominator_value = total.denominator - total.live;
        s.columns[0] = {nullptr, s.left, in.tokens};
        s.columns[1] = {nullptr, s.right, in.tokens};
        *s.term = {nullptr, 0, 1};
        if (!valid) atomicAnd(out.valid, 0u);
    }
    channel.store(*in.transcript);
}

__global__ void shift(AttentionClaim in, Scratch s) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < in.tokens) s.right[i] = s.right[i] + *s.gamma;
}

__global__ void finish(AttentionClaim in, AttentionClaimOutput out, Scratch s, unsigned bits) {
    Ext live{1, 0};
    if (in.tokens != (1u << bits)) {
        live = {};
        Ext prefix{1, 0};
        for (unsigned i = bits; i; --i) {
            const Ext coordinate = out.key_point[i - 1], left = Ext{1, 0} - coordinate;
            if (in.tokens & (1u << (i - 1))) {
                live = live + prefix * left;
                prefix = prefix * coordinate;
            } else prefix = prefix * left;
        }
    }
    *out.exponent_value = s.terminal[0];
    *out.value_value = s.terminal[1] - *s.gamma * live;
    const Ext expected = s.terminal[0] * s.terminal[1];
    if (expected.c0 != s.final_claim->c0 || expected.c1 != s.final_claim->c1) atomicAnd(out.valid, 0u);
}

} // namespace

size_t attention_claim_workspace_bytes(AttentionClaim in) {
    if (!supported(in)) return 0;
    Arena a{nullptr};
    scratch(a, in);
    return a.bytes;
}

cudaError_t record_attention_claim(AttentionClaim in, AttentionClaimOutput out,
                                  void* memory, size_t bytes, cudaStream_t stream) {
    const size_t need = attention_claim_workspace_bytes(in);
    const unsigned bits = in.tokens ? log_size(in.tokens) : 0;
    if (!need || !memory || uintptr_t(memory) % alignof(Ext) || bytes < need ||
        !in.anchor || !in.exponent || !in.value || !in.transcript || !out.proof ||
        (bits && !out.key_point) || !out.numerator || !out.exponent_value ||
        !out.value_value || !out.denominator_value || !out.valid) return cudaErrorInvalidValue;
    for (unsigned i = 0; i < in.chunks; ++i) if (!in.exponent_digit[i]) return cudaErrorInvalidValue;
    Arena a{static_cast<uint8_t*>(memory)};
    const auto s = scratch(a, in);
    const unsigned count = (in.tokens + threads - 1) / threads;
    const unsigned widest = in.tokens > in.width ? in.tokens : in.width;
    weights<<<(widest + threads - 1) / threads, threads, 0, stream>>>(in, s, bits, log_size(in.width));
    values<<<in.tokens, 32, 0, stream>>>(in, s);
    const unsigned tiles = (in.tokens + query_rows - 1) / query_rows;
    exponents<<<dim3(count, tiles), threads, 0, stream>>>(in, out, s);
    merge_exponents<<<count, threads, 0, stream>>>(in, s, tiles);
    partials<<<count, threads, 0, stream>>>(in, s);
    start<<<1, 32, 0, stream>>>(in, out, s, count);
    shift<<<count, threads, 0, stream>>>(in, s);
    const auto product = contraction(in, s);
    const auto status = record_product(product, {out.proof + 32, out.key_point, s.terminal, out.valid,
        s.final_claim}, s.work, product_workspace_bytes(product), stream);
    if (status != cudaSuccess) return status;
    finish<<<1, 1, 0, stream>>>(in, out, s, bits);
    return cudaPeekAtLastError();
}

} // namespace qwen_cuda
