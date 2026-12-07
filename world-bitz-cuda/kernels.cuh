#pragma once

#include "shake.cuh"

// Compile-time selections for the single-rental comparison:
// 1 = fold tables, 2 = shared XOR, 4 = multiple dense tiles per block.
#ifndef BITZ_GKR_VARIANT
#define BITZ_GKR_VARIANT 7
#endif

namespace bitz_cuda {

constexpr unsigned threads = 256;
constexpr unsigned reduce_tile = 512;
constexpr unsigned tail_elements = 256;
constexpr unsigned transpose_rows = 256;
constexpr unsigned transpose_columns = 64;
constexpr unsigned warp_mask = 0xffffffffu;
using Index = uint64_t;

struct WidePair { F256 value, leading; };
struct FieldPair { F128 value, leading; };
struct Children { F128 l0, l1, r0, r1; };
struct Weights {
    const F128* inner;
    const F128* outer;
    Index width;
    Index groups;
};

__device__ __forceinline__ F128 mul(F128 a, F128 b) { return ghash_mul_karatsuba(a, b); }
__device__ __forceinline__ F128 add(F128 a, F128 b) { return f128_add(a, b); }
__device__ __forceinline__ F128 fold(F128 a, F128 b, F128 r) { return add(a, mul(r, add(a, b))); }

__device__ __forceinline__ void merge(WidePair& sum, const WidePair& value) {
    f256_xor(sum.value, value.value);
    f256_xor(sum.leading, value.leading);
}

__device__ __forceinline__ u64 warp_xor(u64 x, unsigned mask = warp_mask) {
    const u64 lo = __reduce_xor_sync(mask, uint32_t(x));
    const u64 hi = __reduce_xor_sync(mask, uint32_t(x >> 32));
    return lo | (hi << 32);
}

__device__ __forceinline__ F256 warp_sum(F256 x) {
    return {warp_xor(x.r0), warp_xor(x.r1), warp_xor(x.r2), warp_xor(x.r3)};
}

__device__ __forceinline__ WidePair block_sum(WidePair x, WidePair* warps) {
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = threadIdx.x >> 5;
    x = {warp_sum(x.value), warp_sum(x.leading)};
    if (lane == 0) warps[warp] = x;
    __syncthreads();
    if (warp == 0) {
        x = lane < threads / 32 ? warps[lane] : WidePair{};
        return {warp_sum(x.value), warp_sum(x.leading)};
    }
    return {};
}

__device__ __forceinline__ FieldPair reduce_pair(WidePair x) {
    return {f256_reduce(x.value), f256_reduce(x.leading)};
}

__device__ __forceinline__ void merge(FieldPair& sum, FieldPair value) {
    sum = {add(sum.value, value.value), add(sum.leading, value.leading)};
}

__device__ __forceinline__ F128 warp_sum(F128 x) {
    return {warp_xor(x.lo), warp_xor(x.hi)};
}

__device__ __forceinline__ FieldPair weighted(WidePair wide, const Weights& eq, Index group) {
    const FieldPair x = reduce_pair(wide);
    if (eq.groups == 1) return x;
    const F128 e = eq.outer[group];
    return {mul(e, x.value), mul(e, x.leading)};
}

__device__ __forceinline__ FieldPair warp_sum(FieldPair x) {
    return {warp_sum(x.value), warp_sum(x.leading)};
}

__device__ __forceinline__ FieldPair block_field_sum(FieldPair x, FieldPair* warps) {
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = threadIdx.x / 32;
    x = warp_sum(x);
    if (!lane) warps[warp] = x;
    __syncthreads();
    if (warp == 0) x = warp_sum(lane < threads / 32 ? warps[lane] : FieldPair{});
    return x;
}

__device__ __forceinline__ void accumulate(WidePair& sum, Children c, bool at_one,
                                           F128 e, bool unit) {
    F128 left = at_one ? c.l1 : c.l0;
    F128 diff = add(c.l0, c.l1);
    if (!unit) {
        left = mul(e, left);
        diff = mul(e, diff);
    }
    f256_xor(sum.value, mul_unreduced_karatsuba(left, at_one ? c.r1 : c.r0));
    f256_xor(sum.leading, mul_unreduced_karatsuba(diff, add(c.r0, c.r1)));
}

__device__ __forceinline__ Index index() {
    return Index(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ __forceinline__ uint32_t spread(uint32_t byte) {
    uint32_t x = (byte | (byte << 12)) & 0x000f000fu;
    x = (x | (x << 6)) & 0x03030303u;
    return (x | (x << 3)) & 0x11111111u;
}

__device__ __forceinline__ uint32_t transpose_word(uint32_t v, unsigned lane) {
    constexpr uint32_t masks[] = {0x55555555u, 0x33333333u, 0x0f0f0f0fu, 0x00ff00ffu, 0x0000ffffu};
    #pragma unroll
    for (unsigned k = 0; k < 5; ++k) {
        unsigned step = 1u << k;
        uint32_t other = __shfl_xor_sync(warp_mask, v, step);
        uint32_t low = masks[k];
        v = (lane & step) ? (v & ~low) | ((other & ~low) >> step)
                          : (v & low) | ((other & low) << step);
    }
    return v;
}

// Use contiguous input loads along rows and contiguous output stores along
// columns. A warp transposes a 32x32 sub-tile in registers between the two.
__global__ void pack_tree(const uint32_t* bits, uint32_t* nibbles, Index rows, Index cols) {
    constexpr unsigned row_words = transpose_rows / 32;
    constexpr unsigned out_words = transpose_columns / 8;
    __shared__ uint32_t in[4][row_words][transpose_columns + 1];
    __shared__ uint32_t out[transpose_rows][out_words + 1];
    const Index col_tiles = cols / transpose_columns;
    const Index row = Index(blockIdx.x) / col_tiles * transpose_rows;
    const Index col = Index(blockIdx.x) % col_tiles * transpose_columns;
    for (unsigned j = threadIdx.x; j < transpose_columns * row_words; j += blockDim.x) {
        const unsigned c = j / row_words, w = j % row_words;
        if (row + 32 * w < rows / 4) {
            const Index offset = (col + c) * (rows / 32) + row / 32 + w;
            #pragma unroll
            for (unsigned q = 0; q < 4; ++q) in[q][w][c] = bits[offset + q * (rows / 128)];
        }
    }
    __syncthreads();
    const unsigned lane = threadIdx.x & 31;
    for (unsigned work = threadIdx.x / 32; work < row_words * 2; work += blockDim.x / 32) {
        const unsigned w = work / 2, c = (work & 1) * 32;
        if (row + 32 * w < rows / 4) {
            uint32_t plane[4];
            #pragma unroll
            for (unsigned q = 0; q < 4; ++q) {
                plane[q] = transpose_word(in[q][w][c + lane], lane);
            }
            #pragma unroll
            for (unsigned k = 0; k < 4; ++k) {
                uint32_t word = 0;
                #pragma unroll
                for (unsigned q = 0; q < 4; ++q) word |= spread((plane[q] >> (k * 8)) & 255) << q;
                out[32 * w + lane][c / 8 + k] = word;
            }
        }
    }
    __syncthreads();
    for (unsigned j = threadIdx.x; j < transpose_rows * out_words; j += blockDim.x) {
        const Index r = row + j / out_words;
        const unsigned w = j % out_words;
        if (r < rows / 4) nibbles[r * (cols / 8) + col / 8 + w] = out[j / out_words][w];
    }
}

__global__ void make_tables(const F128* images, F128* tables, Index groups) {
    const Index g = index();
    if (g >= groups) return;
    F128 t[16];
    t[0] = {1, 0};
    #pragma unroll
    for (unsigned q = 0; q < 4; ++q) {
        const F128 value = images[g + q * groups];
        t[1u << q] = value;
        #pragma unroll
        for (unsigned k = 1; k < (1u << q); ++k) t[(1u << q) + k] = mul(t[k], value);
    }
    #pragma unroll
    for (unsigned k = 0; k < 16; ++k) tables[16 * g + k] = t[k];
}

// The same products are reused by all column tiles that share a table.
__global__ void make_products(const F128* tables, F128* products, Index groups) {
    const Index j = index(), g = j / 16;
    const unsigned p = j & 15;
    if (g >= groups) return;
    const F128* t = tables + g * 16;
    products[j] = mul(add(t[p & 2], t[p & 1]), add(t[p & 8], t[p & 4]));
    if (g < groups / 2) {
        const F128* u = t + groups * 8;
        F128* cross = products + groups * 16 + g * 32;
        cross[p] = mul(u[p & 5], t[p & 10]);
        cross[p + 16] = mul(t[p & 5], u[p & 10]);
    }
}

__device__ __forceinline__ unsigned nibble(const uint32_t* bits, Index j) {
    return (bits[j / 8] >> (4 * (j & 7))) & 15;
}

__global__ void start_upper(const uint32_t* bits, const F128* tables, F128* out,
                            unsigned col_log, Index size) {
    const Index j = index();
    if (j < size) {
        const Index b = j + size;
        out[j] = mul(tables[(j >> col_log) * 16 + nibble(bits, j)],
                     tables[(b >> col_log) * 16 + nibble(bits, b)]);
    }
}

__global__ void product_layer(const F128* in, F128* out, Index size) {
    const Index j = index();
    if (j < size) out[j] = mul(in[j], in[j + size]);
}

// Both intermediate products are still needed by their own GKR layer.
__global__ void product_two_layers(const F128* in, F128* mid, F128* out, Index size) {
    const Index j = index();
    if (j < size) {
        const F128 left = mul(in[j], in[j + 2 * size]);
        const F128 right = mul(in[j + size], in[j + 3 * size]);
        mid[j] = left;
        mid[j + size] = right;
        out[j] = mul(left, right);
    }
}

// Prefix level k starts at 2^k-1. Generate each factor with one multiplication
// per preceding entry, keeping both results (e + z*e, z*e).
__global__ void eq_seed(const F128* point, F128* table, unsigned start, unsigned rounds) {
    if (!threadIdx.x) table[0] = {1, 0};
    __syncthreads();
    for (unsigned i = 0; i < rounds; ++i) {
        const unsigned size = 1u << i;
        if (threadIdx.x < size) {
            const F128 e = table[size - 1 + threadIdx.x];
            const F128 half = mul(point[start + i], e);
            table[2 * size - 1 + threadIdx.x] = add(e, half);
            table[3 * size - 1 + threadIdx.x] = half;
        }
        __syncthreads();
    }
}

// Each thread owns one subtree. Publish both prefix levels for the sumcheck.
__global__ void eq_extend(const F128* point, F128* table, unsigned start, unsigned round,
                          bool two_levels) {
    const Index j = index(), size = Index(1) << round;
    if (j >= size) return;
    const F128 e = table[size - 1 + j];
    const F128 hi = mul(point[start + round], e);
    const F128 lo = add(e, hi);
    table[2 * size - 1 + j] = lo;
    table[3 * size - 1 + j] = hi;
    if (two_levels) {
        const F128 z = point[start + round + 1];
        const F128 lo_hi = mul(z, lo), hi_hi = mul(z, hi);
        table[4 * size - 1 + j] = add(lo, lo_hi);
        table[5 * size - 1 + j] = add(hi, hi_hi);
        table[6 * size - 1 + j] = lo_hi;
        table[7 * size - 1 + j] = hi_hi;
    }
}

__device__ __forceinline__ F128 output_weight(F128 x, const F128* images, Index j) {
    return images ? mul(x, add(images[j], {1, 0})) : x;
}

__global__ void eq_output_seed(const F128* point, F128* table, unsigned rounds,
                                const F128* images, const GkrState* state, F128* target) {
    if (!threadIdx.x) {
        table[0] = {1, 0};
        if (target) *target = add(state->leaf, {1, 0});
    }
    __syncthreads();
    for (unsigned i = 0; i < rounds; ++i) {
        const unsigned size = 1u << i, j = threadIdx.x;
        if (j < size) {
            const F128 e = table[j], high = mul(point[i], e);
            const F128* factors = i + 1 == rounds ? images : nullptr;
            table[j] = output_weight(add(e, high), factors, j);
            table[size + j] = output_weight(high, factors, size + j);
        }
        __syncthreads();
    }
}

__global__ void eq_output_extend(const F128* point, F128* table, unsigned round, bool two_levels,
                                 const F128* images) {
    const Index j = index(), size = Index(1) << round;
    if (j >= size) return;
    const F128 e = table[j], hi = mul(point[round], e), lo = add(e, hi);
    if (two_levels) {
        const F128 z = point[round + 1];
        const F128 lo_hi = mul(z, lo), hi_hi = mul(z, hi);
        table[j] = output_weight(add(lo, lo_hi), images, j);
        table[size + j] = output_weight(add(hi, hi_hi), images, size + j);
        table[2 * size + j] = output_weight(lo_hi, images, 2 * size + j);
        table[3 * size + j] = output_weight(hi_hi, images, 3 * size + j);
    } else {
        table[j] = output_weight(lo, images, j);
        table[size + j] = output_weight(hi, images, size + j);
    }
}

__device__ __forceinline__ Weights weights(const F128* low, const F128* high,
                                            unsigned split, unsigned axis) {
    const Index width = Index(1) << (axis < split ? axis : split);
    const Index groups = (Index(1) << axis) / width;
    return {low + width - 1, high + groups - 1, width, groups};
}

template<unsigned Depth>
__device__ __forceinline__ Children from_table(const uint32_t* bits, const F128* t,
                                                unsigned s, Index j, Index stride) {
    if constexpr (Depth == 0) {
        const unsigned p = nibble(bits, j);
        const F128* a = t + (j >> s) * 16;
        return {a[p & 1], a[p & 2], a[p & 4], a[p & 8]};
    } else if constexpr (Depth == 1) {
        const Index k = j + stride;
        const unsigned p = nibble(bits, j), q = nibble(bits, k);
        const F128* a = t + (j >> s) * 16;
        const F128* b = t + (k >> s) * 16;
        return {a[p & 5], b[q & 5], a[p & 10], b[q & 10]};
    } else {
        const Index k = j + stride, l = k + stride, m = l + stride;
        return {t[(j >> s) * 16 + nibble(bits, j)], t[(k >> s) * 16 + nibble(bits, k)],
                t[(l >> s) * 16 + nibble(bits, l)], t[(m >> s) * 16 + nibble(bits, m)]};
    }
}

#if BITZ_GKR_VARIANT & 2
struct Bucket { uint32_t word[4]; };

__device__ __forceinline__ void bucket_xor(Bucket* row, unsigned key, F128 e) {
    auto* dst = row[key].word;
    atomicXor(dst, uint32_t(e.lo));
    atomicXor(dst + 1, uint32_t(e.lo >> 32));
    atomicXor(dst + 2, uint32_t(e.hi));
    atomicXor(dst + 3, uint32_t(e.hi >> 32));
}

__device__ __forceinline__ F128 bucket_value(const Bucket& bucket) {
    const auto* word = bucket.word;
    return {u64(word[0]) | (u64(word[1]) << 32), u64(word[2]) | (u64(word[3]) << 32)};
}
#else
using Bucket = F128;

__device__ __forceinline__ F128 bucket_value(const Bucket& bucket) { return bucket; }

__device__ __forceinline__ void bucket_xor(F128* row, unsigned key, F128 e, unsigned live) {
    const unsigned group = __match_any_sync(live, key);
    const F128 total{warp_xor(e.lo, group), warp_xor(e.hi, group)};
    if ((threadIdx.x & 31) == __ffs(group) - 1) {
        row[key] = add(row[key], total);
    }
    // Each bucket is private to this warp. Finish this key update before
    // another iteration can select a different representative for the key.
    __syncwarp(live);
}
#endif

template<unsigned Depth>
__global__ void compressed_message(const uint32_t* bits, const F128* tables, const F128* products,
                                    Index table_groups, unsigned col_log, const F128* lo,
                                    const F128* hi, unsigned split, unsigned axis,
                                    const GkrState* state, FieldPair* partial) {
    __shared__ WidePair warps[threads / 32];
    const auto eq = weights(lo, hi, split, axis);
    const Index span = eq.width; // for LUT round 1, this never spans a table's column run
    const unsigned local = threadIdx.x;
    const Index base = Index(blockIdx.x) * span;
    const Index stride = Index(1) << axis;
    const bool at_one = (state->point[axis].lo | state->point[axis].hi) == 0;
    WidePair sum{};
    if constexpr (Depth == 2) {
        for (Index k = local; k < span; k += threads) {
            accumulate(sum, from_table<Depth>(bits, tables, col_log, base + k, stride),
                       at_one, eq.inner[k], span == 1);
        }
    } else {
        constexpr unsigned bins = Depth == 0 ? 16 : 64;
        __shared__ Bucket buckets[(threads / 32) * bins];
        for (unsigned k = threadIdx.x; k < (threads / 32) * bins; k += blockDim.x) buckets[k] = {};
        __syncthreads();
#if BITZ_GKR_VARIANT & 2
        Bucket* bucket = buckets + (threadIdx.x / 32) * bins;
        for (Index k = local; k < span; k += threads) {
            const Index j = base + k;
            const unsigned p = nibble(bits, j);
            const F128 e = eq.inner[k];
            bucket_xor(bucket, p, e);
            if constexpr (Depth == 1) {
                const unsigned q = nibble(bits, j + stride);
                bucket_xor(bucket + 16, q, e);
                bucket_xor(bucket + 32, (q & 5) | (p & 10), e);
                bucket_xor(bucket + 48, (p & 5) | (q & 10), e);
            }
        }
#else
        Bucket* bucket = buckets + (threadIdx.x / 32) * bins;
        for (Index start = 0; start < span; start += threads) {
            const Index k = start + local;
            const unsigned live = __ballot_sync(warp_mask, k < span);
            if (k < span) {
                const Index j = base + k;
                const unsigned p = nibble(bits, j);
                const F128 e = eq.inner[k];
                bucket_xor(bucket, p, e, live);
                if constexpr (Depth == 1) {
                    const unsigned q = nibble(bits, j + stride);
                    bucket_xor(bucket + 16, q, e, live);
                    bucket_xor(bucket + 32, (q & 5) | (p & 10), e, live);
                    bucket_xor(bucket + 48, (p & 5) | (q & 10), e, live);
                }
            }
        }
#endif
        __syncthreads();
        if (local < bins) {
            const unsigned k = local, p = k & 15;
            const Index g = base >> col_log;
            F128 e{};
            for (unsigned w = 0; w < threads / 32; ++w)
                e = add(e, bucket_value(buckets[w * bins + k]));
            if constexpr (Depth == 0) {
                sum.value = mul_unreduced_karatsuba(e, tables[g * 16 + (p & (at_one ? 10 : 5))]);
                sum.leading = mul_unreduced_karatsuba(e, products[g * 16 + p]);
            } else {
                F128 value;
                if (k < 16) value = tables[g * 16 + p];
                else if (k < 32) value = tables[((base + stride) >> col_log) * 16 + p];
                else value = products[table_groups * 16 + g * 32 + k - 32];
                sum.leading = mul_unreduced_karatsuba(e, value);
                if (k / 16 == unsigned(at_one)) sum.value = sum.leading;
            }
        }
    }
    sum = block_sum(sum, warps);
    if (!threadIdx.x) partial[blockIdx.x] = weighted(sum, eq, blockIdx.x);
}

template<unsigned Depth>
__device__ __forceinline__ Children bind_packed(const uint32_t* bits, const F128* tables,
    unsigned s, Index j, Index half, F128 r) {
    const Children a = from_table<Depth>(bits, tables, s, j, 2 * half);
    const Children b = from_table<Depth>(bits, tables, s, j + half, 2 * half);
    return {fold(a.l0, a.l1, r), fold(b.l0, b.l1, r),
            fold(a.r0, a.r1, r), fold(b.r0, b.r1, r)};
}

#if BITZ_GKR_VARIANT & 1
// The active challenge already exists. Only the row group and the packed
// bit pattern vary; all columns in that row group use the same table.
template<unsigned Depth, bool Second = false>
__global__ void make_fold_tables(const F128* tables, F128* out, Index groups,
                                 unsigned axis, const GkrState* state) {
    constexpr unsigned width = Depth == 0 ? 8 : 16;
    const Index i = index(), group = i / width;
    if (group >= groups) return;
    const unsigned pattern = i % width;
    const F128 r = state->next[axis + 1];
    const auto* table = tables + group * 16;
    if constexpr (Depth == 0) {
        const unsigned bit = (pattern & 4) ? 2 : 0;
        const unsigned a = ((pattern & 1) != 0) << bit;
        const unsigned b = ((pattern & 2) != 0) << (bit + 1);
        if constexpr (Second) {
            const F128 first = state->next[axis + 2];
            const F128 scale = group < groups / 2 ? add({1, 0}, r) : r;
            out[i] = mul(scale, fold(table[a], table[b], first));
        } else {
            out[i] = fold(table[a], table[b], r);
        }
    } else {
        const Index stride = groups >> Depth;
        const F128 scale = (group & stride) ? r : add({1, 0}, r);
        out[i] = mul(scale, table[pattern]);
    }
}

template<bool Right>
__device__ __forceinline__ F128 folded_leaf(const uint32_t* bits, const F128* tables,
                                            unsigned s, Index j) {
    const unsigned p = nibble(bits, j);
    const unsigned slot = Right ? 4 + (p >> 2) : p & 3;
    return tables[(j >> s) * 8 + slot];
}

template<unsigned Depth, bool Second>
__device__ __forceinline__ Children folded_from_table(const uint32_t* bits, const F128* tables,
                                                     unsigned s, Index j, Index half) {
    if constexpr (Depth == 0) {
        const Index k = j + half;
        Children c{folded_leaf<false>(bits, tables, s, j), folded_leaf<false>(bits, tables, s, k),
                   folded_leaf<true>(bits, tables, s, j), folded_leaf<true>(bits, tables, s, k)};
        if constexpr (Second) {
            c.l0 = add(c.l0, folded_leaf<false>(bits, tables, s, j + 2 * half));
            c.l1 = add(c.l1, folded_leaf<false>(bits, tables, s, k + 2 * half));
            c.r0 = add(c.r0, folded_leaf<true>(bits, tables, s, j + 2 * half));
            c.r1 = add(c.r1, folded_leaf<true>(bits, tables, s, k + 2 * half));
        }
        return c;
    } else {
        const Children a = from_table<Depth>(bits, tables, s, j, 2 * half);
        const Children b = from_table<Depth>(bits, tables, s, j + half, 2 * half);
        return {add(a.l0, a.l1), add(b.l0, b.l1), add(a.r0, a.r1), add(b.r0, b.r1)};
    }
}
#endif

template<unsigned Depth>
inline constexpr unsigned dense_tile =
    ((BITZ_GKR_VARIANT & 4) && Depth >= 3) ? threads * 4 : threads;

template<bool Fold>
__device__ __forceinline__ Children dense_pair(F128* left, F128* right, Index j, Index half,
                                               F128 r) {
    if constexpr (!Fold) {
        return {left[j], left[j + half], right[j], right[j + half]};
    } else {
        Children c = {fold(left[j], left[j + 2 * half], r),
                      fold(left[j + half], left[j + 3 * half], r),
                      fold(right[j], right[j + 2 * half], r),
                      fold(right[j + half], right[j + 3 * half], r)};
        left[j] = c.l0; left[j + half] = c.l1;
        right[j] = c.r0; right[j + half] = c.r1;
        return c;
    }
}

enum class LeafMode { store, omit_store, recompute };

// Depth 0..2 binds the compressed first round and accumulates round two on
// the fly. Depth 3 starts with dense input. Depth 4 binds one challenge.
template<unsigned Depth, LeafMode Mode = LeafMode::store>
__global__ void message(F128* left, F128* right, const uint32_t* bits, const F128* tables,
                        unsigned col_log, const F128* lo, const F128* hi, unsigned split,
                        unsigned axis, const GkrState* state, FieldPair* partial) {
    __shared__ WidePair warps[threads / 32];
    const auto eq = weights(lo, hi, split, axis);
    const Index span = eq.width < dense_tile<Depth> ? eq.width : dense_tile<Depth>;
    const Index base = Index(blockIdx.x) * span;
    const Index half = Index(1) << axis, inner = base & (eq.width - 1);
    const bool at_one = (state->point[axis].lo | state->point[axis].hi) == 0;
    const F128 r = Depth == 3 ? F128{} : state->next[axis + 1];
    WidePair sum{};
    for (Index k = threadIdx.x; k < span; k += blockDim.x) {
        const Index j = base + k;
        Children c;
        if constexpr (Depth < 3) {
#if BITZ_GKR_VARIANT & 1
            c = folded_from_table<Depth, Mode == LeafMode::recompute>(bits, tables, col_log, j, half);
#else
            if constexpr (Mode == LeafMode::recompute) {
                static_assert(Depth == 0);
                const F128 first = state->next[axis + 2];
                const Children a = bind_packed<0>(bits, tables, col_log, j, 2 * half, first);
                const Children b = bind_packed<0>(bits, tables, col_log, j + half, 2 * half, first);
                c = {fold(a.l0, a.l1, r), fold(b.l0, b.l1, r),
                     fold(a.r0, a.r1, r), fold(b.r0, b.r1, r)};
            } else {
                c = bind_packed<Depth>(bits, tables, col_log, j, half, r);
            }
#endif
            if constexpr (Mode != LeafMode::omit_store) {
                left[j] = c.l0; left[j + half] = c.l1;
                right[j] = c.r0; right[j + half] = c.r1;
            }
        } else {
            c = dense_pair<Depth == 4>(left, right, j, half, r);
        }
        accumulate(sum, c, at_one, eq.inner[inner + k], half == 1);
    }
    sum = block_sum(sum, warps);
    if (!threadIdx.x) partial[blockIdx.x] = weighted(sum, eq, base / eq.width);
}

__device__ __forceinline__ FieldPair partial_sum(const FieldPair* input, Index begin, Index end,
                                                 FieldPair* warps) {
    FieldPair sum{};
    for (Index j = begin + threadIdx.x; j < end; j += blockDim.x) merge(sum, input[j]);
    return block_field_sum(sum, warps);
}

__global__ void reduce(const FieldPair* input, Index size, FieldPair* output) {
    __shared__ FieldPair warps[threads / 32];
    const Index begin = Index(blockIdx.x) * reduce_tile;
    const Index end = begin + reduce_tile < size ? begin + reduce_tile : size;
    const auto sum = partial_sum(input, begin, end, warps);
    if (!threadIdx.x) output[blockIdx.x] = sum;
}

__device__ __forceinline__ void emit(ShakeLane& shake, F128* out, F128 a, F128 b) {
    if (shake.lane == 0) { out[0] = a; out[1] = b; }
    shake.absorb(a, b);
}

__device__ __forceinline__ void emit_sums(ShakeLane& shake, F128* out, const FieldPair& sum,
                                          F128 scale) {
    F128 a{}, b{};
    if (shake.lane == 0) a = mul(scale, sum.value);
    if (shake.lane == 1) b = mul(scale, sum.leading);
    a = {lane_word(a.lo, 0), lane_word(a.hi, 0)};
    b = {lane_word(b.lo, 1), lane_word(b.hi, 1)};
    emit(shake, out, a, b);
}

__device__ __forceinline__ u64 diagnostic_stamp(bool enabled) {
    u64 result = 0;
    if (enabled && !threadIdx.x) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(result) :: "memory");
    return result;
}

__device__ __forceinline__ void diagnostic_add(u64* counter, u64 start) {
    if (counter && !threadIdx.x) *counter += diagnostic_stamp(true) - start;
}

__global__ void finish_round(const FieldPair* input, Index count, GkrState* state, F128* out,
                             unsigned axis, GkrTiming* timing) {
    __shared__ FieldPair warps[threads / 32];
    const auto reduction = diagnostic_stamp(timing);
    const auto sum = partial_sum(input, 0, count, warps);
    diagnostic_add(timing ? &timing->finish_reduce_ns : nullptr, reduction);
    if (threadIdx.x < 32) {
        ShakeLane shake(state->shake);
        const auto hash = diagnostic_stamp(timing);
        emit_sums(shake, out, sum, state->equality);
        const F128 r = shake.sample();
        diagnostic_add(timing ? &timing->shake_ns : nullptr, hash);
        if (!threadIdx.x) {
            state->next[axis] = r;
            state->equality = mul(state->equality, add({1, 0}, add(r, state->point[axis])));
        }
        shake.save_absorbing(state->shake);
    }
}

template<unsigned PackedDepth = 3>
__global__ void layer_tail(F128* left, F128* right, const F128* lo, const F128* hi,
                           unsigned split, unsigned axes, unsigned top, bool pending,
                           const uint32_t* bits, const F128* tables, unsigned columns,
                           GkrState* state, F128* out, GkrTiming* timing) {
    __shared__ WidePair warps[threads / 32];
    __shared__ F128 shared_left[tail_elements], shared_right[tail_elements];
    __shared__ F128 next_r, left_end, right_end;
    ShakeLane shake;
    const bool transcript = threadIdx.x < 32;
    if (transcript) shake = ShakeLane(state->shake);
    F128 r = pending ? state->next[top + 1] : F128{};
    bool staged = false;
    for (int axis = int(top); axis >= 0; --axis) {
        const auto arithmetic = diagnostic_stamp(timing);
        const auto eq = weights(lo, hi, split, unsigned(axis));
        const Index half = Index(1) << axis;
        const bool packed = PackedDepth < 3 && unsigned(axis) == top;
        const Index live = half << (1 + (packed ? 0 : pending));
        if (!staged && live <= tail_elements) {
            if (!packed) {
                for (Index j = threadIdx.x; j < live; j += blockDim.x) {
                    shared_left[j] = left[j];
                    shared_right[j] = right[j];
                }
            }
            __syncthreads();
            left = shared_left;
            right = shared_right;
            staged = true;
        }
        const F128 z = state->point[axis];
        const bool at_one = (z.lo | z.hi) == 0;
        FieldPair all{};
        for (Index group = 0; group < eq.groups; ++group) {
            WidePair sum{};
            for (Index k = threadIdx.x; k < eq.width; k += blockDim.x) {
                const Index j = group * eq.width + k;
                Children c;
                if (packed) {
                    c = bind_packed<PackedDepth>(bits, tables, columns, j, half, r);
                    left[j] = c.l0; left[j + half] = c.l1;
                    right[j] = c.r0; right[j + half] = c.r1;
                } else {
                    c = pending ? dense_pair<true>(left, right, j, half, r)
                                : dense_pair<false>(left, right, j, half, r);
                }
                accumulate(sum, c, at_one, eq.inner[k], half == 1);
            }
            sum = block_sum(sum, warps);
            if (threadIdx.x < 2) merge(all, weighted(sum, eq, group));
            __syncthreads();
        }
        if (transcript) {
            diagnostic_add(timing ? &timing->tail_arithmetic_ns : nullptr, arithmetic);
            const auto hash = diagnostic_stamp(timing);
            emit_sums(shake, out + 2 * (top - axis), all, state->equality);
            const F128 challenge = shake.sample();
            diagnostic_add(timing ? &timing->shake_ns : nullptr, hash);
            if (!threadIdx.x) {
                next_r = state->next[axis] = challenge;
                state->equality = mul(state->equality, add({1, 0}, add(z, challenge)));
            }
        }
        __syncthreads();
        r = next_r;
        pending = true;
    }
    if (!threadIdx.x) left_end = fold(left[0], left[1], r);
    if (threadIdx.x == 1) right_end = fold(right[0], right[1], r);
    __syncthreads();
    if (transcript) {
        const auto hash = diagnostic_stamp(timing);
        emit(shake, out + 2 * (top + 1), left_end, right_end);
        const F128 t = shake.sample();
        diagnostic_add(timing ? &timing->shake_ns : nullptr, hash);
        shake.save(state->shake);
        if (!threadIdx.x) {
            state->next[axes] = t;
            state->leaf = fold(left_end, right_end, t);
            state->equality = {1, 0};
        }
    }
    __syncthreads();
    for (unsigned j = threadIdx.x; j <= axes; j += blockDim.x) state->point[j] = state->next[j];
}

} // namespace bitz_cuda
