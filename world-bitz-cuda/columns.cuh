#pragma once

#include "post_blake3.cuh"

namespace bitz_cuda {

constexpr unsigned column_words_per_tile = 256;
constexpr unsigned column_warps = 8;
static_assert(sizeof(Integer128) == 16);

__device__ __forceinline__ Integer128 integer_add(Integer128 a, Integer128 b) {
    const u64 lo = a.lo + b.lo;
    return {lo, a.hi + b.hi + (lo < a.lo)};
}

__device__ __forceinline__ Integer128 integer_warp_sum(Integer128 sum) {
    for (int step = 16; step; step /= 2) {
        const Integer128 other{__shfl_down_sync(0xffffffffu, sum.lo, step),
                               __shfl_down_sync(0xffffffffu, sum.hi, step)};
        sum = integer_add(sum, other);
    }
    return sum;
}

__global__ void column_tiles(const uint32_t* bits, const Integer128* exponents,
                             Integer128* partials, uint64_t words, unsigned words_per_tile,
                             unsigned warps_per_tile, uint64_t tiles_per_column,
                             uint64_t tile_count) {
    __shared__ Integer128 totals[column_warps];
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned tiles_per_block = column_warps / warps_per_tile;
    const uint64_t tile = uint64_t(blockIdx.x) * tiles_per_block + warp / warps_per_tile;
    Integer128 sum{};
    if (tile < tile_count) {
        const uint64_t col = tile / tiles_per_column;
        const uint64_t first = (tile % tiles_per_column) * words_per_tile;
        for (unsigned k = warp % warps_per_tile; k < words_per_tile; k += warps_per_tile) {
            const auto word = first + k;
            const uint32_t packed = __shfl_sync(0xffffffffu,
                lane == 0 ? bits[col * words + word] : 0u, 0);
            if ((packed >> lane) & 1u) sum = integer_add(sum, exponents[word * 32 + lane]);
        }
    }
    sum = integer_warp_sum(sum);
    if (warps_per_tile == 1) {
        if (lane == 0 && tile < tile_count) partials[tile] = sum;
        return;
    }
    if (lane == 0) totals[warp] = sum;
    __syncthreads();
    if (warp % warps_per_tile == 0) {
        sum = lane < warps_per_tile ? totals[warp + lane] : Integer128{};
        sum = integer_warp_sum(sum);
        if (lane == 0 && tile < tile_count) partials[tile] = sum;
    }
}

__global__ void column_totals(const Integer128* partials, Integer128* sums,
                              uint64_t tiles_per_column, uint64_t columns) {
    const uint64_t col = uint64_t(blockIdx.x) * column_warps + threadIdx.x / 32;
    if (col >= columns) return;
    const unsigned lane = threadIdx.x % 32;
    Integer128 sum{};
    for (uint64_t tile = lane; tile < tiles_per_column; tile += 32)
        sum = integer_add(sum, partials[col * tiles_per_column + tile]);
    sum = integer_warp_sum(sum);
    if (lane == 0) sums[col] = sum;
}

__global__ void column_row_images(const Integer128* exponents, const F128* powers,
                                  F128* images, uint64_t rows) {
    const uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const auto exponent = exponents[row];
    F128 product{1, 0};
    const u64 limbs[2] = {exponent.lo, exponent.hi};
    for (unsigned limb = 0; limb < 2; ++limb) {
        u64 remaining = limbs[limb];
        for (unsigned window = 0; remaining; ++window, remaining >>= 8) {
            const unsigned digit = unsigned(remaining) & 255u;
            if (digit) product = mul(product, powers[256 * (8 * limb + window) + digit]);
        }
    }
    images[row] = product;
}

constexpr unsigned column_records_per_chunk = 64;
constexpr unsigned column_hash_tail = 64;
static_assert(column_records_per_chunk * sizeof(Integer128) == 1024);
static __device__ __constant__ char column_binding_label[] = "bitz/columns/blake3/v1";

__global__ void column_blake_chunks(const Integer128* sums, Index count, BlakeCv* out,
                                    GkrTiming* timing) {
    const Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    if (!i && timing) timing->column_hash_start_ns = diagnostic_stamp(true);
    if (i < count)
        out[i] = blake_full_chunk(sums + i * column_records_per_chunk, i, blake_iv_cv(), 0);
}

__global__ void column_blake_parents(const BlakeCv* in, Index count, BlakeCv* out) {
    const Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        out[i] = blake_parent_cv(in[2 * i], in[2 * i + 1], blake_iv_cv(), 0);
}

__global__ void column_challenges(const ShakeState* start, const BlakeCv* nodes, unsigned count,
                                  GkrState* prefix, unsigned column_log, GkrTiming* timing) {
    constexpr unsigned label_bytes = sizeof(column_binding_label) - 1;
    __shared__ BlakeCv tree[column_hash_tail];
    __shared__ uint8_t binding[label_bytes + 8 + 32];
    const unsigned lane = threadIdx.x;
    if (lane < count) tree[lane] = nodes[lane];
    if (lane + 32 < count) tree[lane + 32] = nodes[lane + 32];
    if (lane < label_bytes) binding[lane] = column_binding_label[lane];
    if (lane < 8) binding[label_bytes + lane] = uint8_t((Index(1) << column_log) >> (8 * lane));
    __syncwarp();

    // Each level writes only the left child of a disjoint pair. The final
    // compression is the BLAKE3 root output, not an internal chaining value.
    for (unsigned stride = 1; 2 * stride < count; stride *= 2) {
        const unsigned left = lane * (2 * stride);
        if (left < count)
            tree[left] = blake_parent_cv(tree[left], tree[left + stride], blake_iv_cv(), 0);
        __syncwarp();
    }
    if (lane == 0) {
        const BlakeCv digest = blake_parent_cv(tree[0], tree[count / 2], blake_iv_cv(), root);
        for (unsigned i = 0; i < 32; ++i)
            binding[label_bytes + 8 + i] = uint8_t(digest.word[i / 4] >> (8 * (i % 4)));
    }
    __syncwarp();

    ShakeLane shake(*start);
    shake.absorb_bytes(binding, sizeof(binding));
    for (unsigned i = 0; i < column_log; ++i) {
        const auto value = shake.sample();
        if (lane == 0) prefix->point[i] = value;
    }
    shake.save(prefix->shake);
    if (timing && lane == 0)
        timing->column_hash_end_ns = diagnostic_stamp(true);
}

} // namespace bitz_cuda
