#pragma once

#include "post.cuh"

namespace bitz_cuda {

constexpr unsigned ring_bits = 128;
constexpr unsigned ring_chunk_words = 64;
constexpr unsigned ring_global_tile = 512;
constexpr unsigned ring_retained_tile = 64;
constexpr unsigned ring_reduce_tile = 256;
static __device__ __constant__ uint8_t ring_claims_label[] = "bitz/pcs/mle-claims/v1";
static __device__ __constant__ uint8_t ring_challenges_label[] = "bitz/pcs/ring-switch-challenges/v1";
static __device__ __constant__ uint8_t ring_ood_label[] = "bitz/pcs/ood-batching/v1";

__device__ constexpr Index ring_min(Index a, Index b) { return a < b ? a : b; }

__global__ void ring_byte_tables(const F128 *weights, F128 *table) {
    __shared__ F128 w[8];
    const unsigned d = threadIdx.x;
    if (d < 8)
        w[d] = weights[8 * blockIdx.x + d];
    __syncthreads();
    F128 a{};
#pragma unroll
    for (unsigned b = 0; b < 8; ++b)
        if (d & (1u << b))
            a = add(a, w[b]);
    table[256 * blockIdx.x + d] = a;
}

__device__ __forceinline__ F128 ring_bit_dot(F128 x, const F128 *table) {
    F128 a{}, b{}, c{}, d{};
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
        a = add(a, table[k * 256 + ((x.lo >> (8 * k)) & 255)]);
        b = add(b, table[(k + 4) * 256 + ((x.lo >> (8 * (k + 4))) & 255)]);
        c = add(c, table[(k + 8) * 256 + ((x.hi >> (8 * k)) & 255)]);
        d = add(d, table[(k + 12) * 256 + ((x.hi >> (8 * (k + 4))) & 255)]);
    }
    return add(add(a, b), add(c, d));
}

__device__ __forceinline__ F128 ring_word(const uint32_t *bits, Index word) {
    const uint4 x = reinterpret_cast<const uint4 *>(bits)[word];
    return {u64(x.x) | (u64(x.y) << 32), u64(x.z) | (u64(x.w) << 32)};
}

// Contract 128 independent bits per word. Each group of four weights gets
// one subset-sum table, shared across the 128 bit positions, as in Flock.
// ColumnTiles keeps the column index outside the row contraction.
template <bool ColumnTiles>
__global__ void ring_contract_bits(const uint32_t *bits, const F128 *row_eq, const F128 *col_eq,
                                   unsigned row_log, Index words, Index tile_words, Index tiles,
                                   F128 *output) {
    __shared__ uint32_t packed[ring_chunk_words * 4];
    __shared__ F128 weights[ring_chunk_words];
    __shared__ F128 sums[(ring_chunk_words / 4) * 16];
    const Index width = Index(1) << row_log;
    const Index tile = blockIdx.x;
    const Index col = tile / tiles;
    const Index start = ColumnTiles ? col * width + (tile % tiles) * tile_words : tile * tile_words;
    const Index stop =
        ColumnTiles ? ring_min(start + tile_words, (col + 1) * width) : ring_min(start + tile_words, words);
    F128 acc{};
    for (Index base = start; base < stop; base += ring_chunk_words) {
        for (unsigned i = threadIdx.x; i < 4 * ring_chunk_words; i += ring_bits)
            packed[i] = base + i / 4 < stop ? bits[4 * base + i] : 0;
        if (threadIdx.x < ring_chunk_words) {
            const Index i = base + threadIdx.x;
            F128 weight{};
            if (i < stop) {
                weight = row_eq[i & (width - 1)];
                if constexpr (!ColumnTiles)
                    weight = row_log ? mul(weight, col_eq[i >> row_log]) : col_eq[i];
            }
            weights[threadIdx.x] = weight;
        }
        __syncthreads();
        for (unsigned j = threadIdx.x; j < (ring_chunk_words / 4) * 16; j += ring_bits)
            sums[j] = select4(weights + 4 * (j / 16), j & 15);
        __syncthreads();
        const unsigned lane_word = threadIdx.x / 32, bit = threadIdx.x & 31;
#pragma unroll 4
        for (unsigned j = 0; j < ring_chunk_words / 4; ++j) {
            unsigned flags = 0;
#pragma unroll
            for (unsigned k = 0; k < 4; ++k)
                flags |= ((packed[16 * j + 4 * k + lane_word] >> bit) & 1u) << k;
            acc = add(acc, sums[16 * j + flags]);
        }
        __syncthreads();
    }
    output[tile * ring_bits + threadIdx.x] = acc;
}

// For narrow columns, retaining 128 field elements per column would expand
// the input. Evaluate the low coordinates by byte tables and reduce a scalar
// per column tile. Full warps can contain multiple short column tiles.
__global__ void ring_direct_columns(const uint32_t *bits, const F128 *row_eq, const F128 *table,
                                    Index width, Index tile_words, Index tiles, Index count,
                                    unsigned subgroup, F128 *partial) {
    const unsigned lane = threadIdx.x & 31, start_lane = lane & ~(subgroup - 1);
    const unsigned mask = unsigned(((Index(1) << subgroup) - 1) << start_lane);
    const Index tile = (Index(blockIdx.x) * threads + threadIdx.x) / subgroup;
    WidePair wide{};
    if (tile < count) {
        const Index col = tile / tiles, start = (tile % tiles) * tile_words;
        for (Index i = lane - start_lane; i < tile_words; i += subgroup) {
            const auto x = ring_bit_dot(ring_word(bits, col * width + start + i), table);
            f256_xor(wide.value, mul_unreduced_karatsuba(x, row_eq[start + i]));
        }
    }
    const F256 v = wide.value;
    const F256 sum{warp_xor(v.r0, mask), warp_xor(v.r1, mask), warp_xor(v.r2, mask), warp_xor(v.r3, mask)};
    if (tile < count && lane == start_lane)
        partial[tile] = f256_reduce(sum);
}

template <bool Keep>
__global__ void ring_join_columns(const F128 *partial, Index tiles, unsigned col_log, const F128 *low_eq,
                                  const F128 *column_weights, const F128 *row_scale, F128 *joined,
                                  F128 *values, F128 *weights) {
    __shared__ WidePair wide[threads / 32];
    __shared__ FieldPair fields[threads / 32];
    const Index col = blockIdx.x;
    F128 result{};
    if constexpr (Keep) {
        if (threadIdx.x < ring_bits) {
            for (Index tile = 0; tile < tiles; ++tile)
                result = add(result, partial[(col * tiles + tile) * ring_bits + threadIdx.x]);
            if (joined) joined[col * ring_bits + threadIdx.x] = result;
        }
        WidePair product{};
        if (threadIdx.x < ring_bits)
            product.value = mul_unreduced_karatsuba(result, low_eq[threadIdx.x]);
        result = reduce_pair(block_sum(product, wide)).value;
    } else {
        for (Index tile = threadIdx.x; tile < tiles; tile += blockDim.x)
            result = add(result, partial[col * tiles + tile]);
        result = block_field_sum({result, {}}, fields).value;
    }
    if (!threadIdx.x) {
        const auto dst = reverse_index(col, col_log);
        values[dst] = result;
        weights[dst] = mul(column_weights[col], *row_scale);
    }
}

// Small columns can be finalized in parallel without one CTA per column.
__global__ void ring_join_short_columns(const F128 *partial, unsigned col_log, const F128 *column_weights,
                                        const F128 *row_scale, F128 *values, F128 *weights) {
    const Index col = Index(blockIdx.x) * threads + threadIdx.x;
    if (col < (Index(1) << col_log)) {
        const auto dst = reverse_index(col, col_log);
        values[dst] = partial[col];
        weights[dst] = mul(column_weights[col], *row_scale);
    }
}

__global__ void ring_reduce_retained(const F128 *retained, const F128 *col_eq, Index columns,
                                     F128 *partial) {
    const Index stop = ring_min(columns, (Index(blockIdx.x) + 1) * ring_retained_tile);
    F256 sum{};
    for (Index j = Index(blockIdx.x) * ring_retained_tile; j < stop; ++j)
        f256_xor(sum, mul_unreduced_karatsuba(retained[j * ring_bits + threadIdx.x], col_eq[j]));
    partial[Index(blockIdx.x) * ring_bits + threadIdx.x] = f256_reduce(sum);
}

__global__ void ring_claim_reduce(const F128 *partial, Index tiles, F128 *claims) {
    __shared__ F128 sums[threads];
    // Contiguous bit positions per warp. Blocks own disjoint groups of 32 bits.
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const unsigned b = blockIdx.x * 32 + lane;
    const Index start = Index(blockIdx.y) * ring_reduce_tile;
    const Index end = ring_min(start + ring_reduce_tile, tiles);
    F128 v{};
    for (Index j = start + warp; j < end; j += threads / 32)
        v = add(v, partial[j * ring_bits + b]);
    sums[threadIdx.x] = v;
    __syncthreads();
    if (!warp) {
        for (unsigned x = 1; x < threads / 32; ++x)
            v = add(v, sums[32 * x + lane]);
        claims[Index(blockIdx.y) * ring_bits + b] = v;
    }
}

template <bool Ood>
__device__ __forceinline__ F128 ring_basis_value(RingBasisFactors factors, Index j) {
    const Index row_mask = (Index(1) << factors.row_log) - 1;
    const auto column = factors.column[j >> factors.row_log];
    const F128 suffix = factors.row_log ? mul(factors.row[j & row_mask], column) : column;
    F128 value = ring_bit_dot(suffix, factors.table);
    if constexpr (Ood) {
        const Index mask = (Index(1) << factors.ood_log) - 1;
        value = add(value, mul(factors.ood_low[j & mask], factors.ood_high[j >> factors.ood_log]));
    }
    return value;
}

template <bool Deferred, bool Ood = false>
__global__ void ring_basis_products(const uint32_t* bits, const F128* basis, RingBasisFactors factors,
                                    Index words, FieldPair* partial) {
    __shared__ WidePair warps[threads / 32];
    F256 product{};
    const Index stride = Index(gridDim.x) * blockDim.x;
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < words; i += stride) {
        const F128 coefficient = Deferred ? ring_basis_value<Ood>(factors, i) : basis[i];
        f256_xor(product, mul_unreduced_karatsuba(ring_word(bits, i), coefficient));
    }
    const auto sum = block_sum({product, {}}, warps);
    if (!threadIdx.x) partial[blockIdx.x] = {f256_reduce(sum.value), {}};
}

__global__ void ring_basis_check(const FieldPair* partial, Index count, const RingState* ring,
                                 unsigned* valid) {
    __shared__ FieldPair warps[threads / 32];
    const auto evaluation = partial_sum(partial, 0, count, warps).value;
    if (!threadIdx.x)
        *valid = ring->valid && evaluation.lo == ring->target.lo && evaluation.hi == ring->target.hi;
}

__global__ void ring_bind(const PostState *post, const uint8_t *statement, Index statement_bytes,
                          unsigned coordinates, const F128 *claims, const F128 *low_eq,
                          const F128 *ood_value, RingState *ring) {
    __shared__ WidePair warps[threads / 32];
    WidePair sum{};
    if (threadIdx.x < ring_bits)
        sum.value = mul_unreduced_karatsuba(claims[threadIdx.x], low_eq[threadIdx.x]);
    const auto check = reduce_pair(block_sum(sum, warps)).value;
    if (threadIdx.x < 32) {
        if (!threadIdx.x)
            ring->valid = post->valid && check.lo == post->evaluation.lo && check.hi == post->evaluation.hi;
        ShakeLane shake(post->shake);
        shake.absorb_bytes(statement, statement_bytes);
        shake.absorb_bytes(reinterpret_cast<const uint8_t *>(post->point), coordinates * sizeof(F128));
        shake.absorb_bytes(reinterpret_cast<const uint8_t *>(&post->evaluation), sizeof(F128));
        shake.absorb_bytes(ring_claims_label, sizeof(ring_claims_label) - 1);
        shake.absorb_bytes(reinterpret_cast<const uint8_t *>(claims), ring_bits * sizeof(F128));
        shake.absorb_bytes(ring_challenges_label, sizeof(ring_challenges_label) - 1);
        for (unsigned i = 0; i < 7; ++i) {
            const auto r = shake.sample();
            if (!threadIdx.x)
                ring->batching_point[i] = r;
        }
        F128 coefficient{};
        if (ood_value) {
            shake.absorb_bytes(ring_ood_label, sizeof(ring_ood_label) - 1);
            coefficient = shake.sample();
        }
        if (!threadIdx.x)
            ring->ood_coefficient = coefficient;
        shake.save(ring->shake);
    }
}

__global__ void ring_target(const F128 *claims, const F128 *batch_eq, const F128 *ood_value,
                            RingState *state) {
    __shared__ WidePair warps[threads / 32];
    WidePair sum{};
    const unsigned bit = threadIdx.x;
    if (bit < ring_bits) {
        F128 transposed{};
        // The same polynomial-basis bit transpose as Flock.
        for (unsigned i = 0; i < 64; ++i) {
            const auto a = claims[i], b = claims[i + 64];
            const u64 x = bit < 64 ? a.lo : a.hi, y = bit < 64 ? b.lo : b.hi;
            transposed.lo |= ((x >> (bit & 63)) & 1u) << i;
            transposed.hi |= ((y >> (bit & 63)) & 1u) << i;
        }
        sum.value = mul_unreduced_karatsuba(transposed, batch_eq[bit]);
    }
    const auto target = reduce_pair(block_sum(sum, warps)).value;
    if (!threadIdx.x)
        state->target = ood_value ? add(target, mul(state->ood_coefficient, *ood_value)) : target;
}

__global__ void ring_scale_ood(F128 *weights, Index count, const RingState *ring) {
    const Index i = Index(blockIdx.x) * threads + threadIdx.x;
    if (i < count)
        weights[i] = mul(ring->ood_coefficient, weights[i]);
}

template <bool Ood>
__global__ void ring_fill_basis(RingBasisFactors factors, F128 *basis) {
    const Index j = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j < factors.count)
        basis[j] = ring_basis_value<Ood>(factors, j);
}

} // namespace bitz_cuda
