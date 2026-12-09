#pragma once

#include "post_blake3.cuh"

namespace bitz_cuda {

constexpr unsigned post_tail_elements = 512;
constexpr unsigned projection_words = 32;
constexpr unsigned projection_log = 12;
constexpr unsigned projection_columns = 1u << projection_log;
constexpr unsigned projection_row_groups = 2;
static __device__ __constant__ uint8_t post_label[] = "bitz/pcs/inner-product-sumcheck/v2";

enum PostMark { post_start, projection_done, rows_done, columns_ready, ring_done };
__global__ void post_mark(PostTiming *timing, PostMark mark) {
    const auto now = diagnostic_stamp(true);
    switch (mark) {
    case post_start:
        timing->start_ns = now;
        break;
    case projection_done:
        timing->projection_done_ns = now;
        break;
    case rows_done:
        timing->rows_done_ns = now;
        break;
    case columns_ready:
        timing->columns_ready_ns = now;
        break;
    case ring_done:
        timing->ring_done_ns = now;
        break;
    }
}

__device__ __forceinline__ Index reverse_index(Index i, unsigned width) {
    return width ? __brevll(i) >> (64 - width) : 0;
}

__device__ __forceinline__ F128 select4(const F128 *weights, unsigned mask) {
    F128 value{};
#pragma unroll
    for (unsigned b = 0; b < 4; ++b)
        if (mask & (1u << b))
            value = add(value, weights[b]);
    return value;
}

__device__ __forceinline__ unsigned bit_plane(uint32_t word, unsigned plane) {
    auto x = (word >> plane) & 0x11111111u;
    x = (x | (x >> 3)) & 0x03030303u;
    x = (x | (x >> 6)) & 0x000f000fu;
    return (x | (x >> 12)) & 255u;
}

__global__ void post_projection_tables(const F128 *columns, Index count, F128 *tables) {
    const Index i = Index(blockIdx.x) * threads + threadIdx.x;
    if (i < count * 4)
        tables[i] = select4(columns + (i / 16) * 4, i & 15);
}

// The GKR layout packs eight columns per word and four row planes per column.
// Eight warps share the byte tables for the same column tile.
__global__ void project_rows(const uint32_t *packed, const F128 *column_tables, Index rows, Index cols,
                             Index tiles, F128 *output) {
    __shared__ F128 table[projection_words * 32];
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const Index tile = Index(blockIdx.x) % tiles;
    constexpr unsigned warps = threads / 32;
    const Index groups = rows / 4;
    const Index first_group = (Index(blockIdx.x) / tiles) * warps * projection_row_groups + warp;
    const Index limit = (tile + 1) * projection_columns;
    const Index end = cols < limit ? cols : limit;
    F128 result[projection_row_groups][4]{};
    for (Index col = tile * projection_columns; col < end; col += 8 * projection_words) {
        for (unsigned i = threadIdx.x; i < projection_words * 32; i += threads) {
            const Index at = (col - tile * projection_columns) * 4 + i;
            if (at < (end - tile * projection_columns) * 4)
                table[i] = column_tables[at];
        }
        __syncthreads();
        if (col + lane * 8 < end) {
#pragma unroll
            for (unsigned g = 0; g < projection_row_groups; ++g) {
                const Index group = first_group + g * warps;
                const uint32_t word = packed[group * (cols / 8) + col / 8 + lane];
#pragma unroll
                for (unsigned plane = 0; plane < 4; ++plane) {
                    const auto mask = bit_plane(word, plane);
                    result[g][plane] = add(result[g][plane], add(table[lane * 32 + (mask & 15)],
                                                                table[lane * 32 + 16 + (mask >> 4)]));
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned g = 0; g < projection_row_groups; ++g) {
#pragma unroll
        for (unsigned plane = 0; plane < 4; ++plane)
            result[g][plane] = warp_sum(result[g][plane]);
        if (!lane) {
            const Index group = first_group + g * warps;
#pragma unroll
            for (unsigned plane = 0; plane < 4; ++plane)
                output[tile * rows + group + plane * groups] = result[g][plane];
        }
    }
}

__global__ void sum_projected_rows(const F128 *parts, F128 *values, const F128 *weights,
                                   F128 *reversed_weights, Index tiles, unsigned log, const F128 *high) {
    __shared__ F128 sums[threads];
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const Index rows = Index(1) << log, i = Index(blockIdx.x) * 32 + lane;
    F128 value{};
    for (Index tile = warp; tile < tiles; tile += threads / 32) {
        const auto part = parts[tile * rows + i];
        value = add(value, high ? mul(part, high[tile]) : part);
    }
    sums[threadIdx.x] = value;
    __syncthreads();
    if (!warp) {
        for (unsigned w = 1; w < threads / 32; ++w)
            value = add(value, sums[w * 32 + lane]);
        const auto dest = reverse_index(i, log);
        values[dest] = value;
        reversed_weights[dest] = weights[i];
    }
}

__device__ __forceinline__ void post_accumulate(WidePair &sum, F128 v0, F128 v1, F128 w0, F128 w1) {
    f256_xor(sum.value, mul_unreduced_karatsuba(v0, w0));
    f256_xor(sum.leading, mul_unreduced_karatsuba(add(v0, v1), add(w0, w1)));
}

template <bool Check>
__global__ void post_axis_message(const F128 *values, const F128 *weights, Index pairs, FieldPair *partial,
                                  F128 *checks) {
    __shared__ WidePair warps[threads / 32];
    WidePair sum{}, check{};
    const Index stride = Index(gridDim.x) * blockDim.x;
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < pairs; i += stride) {
        const auto a = values[i], b = values[i + pairs], w = weights[i], z = weights[i + pairs];
        post_accumulate(sum, a, b, w, z);
        if constexpr (Check)
            f256_xor(check.value, mul_unreduced_karatsuba(b, z));
    }
    const auto part = reduce_pair(block_sum(sum, warps));
    if (!threadIdx.x)
        partial[blockIdx.x] = part;
    if constexpr (Check) {
        __syncthreads();
        const auto odd = reduce_pair(block_sum(check, warps));
        if (!threadIdx.x)
            checks[blockIdx.x] = add(part.value, odd.value);
    }
}

// Each thread reads its four entries before writing its two entries in the
// front half. The values it just folded also supply the next message.
__global__ void post_axis_fold(F128 *values, F128 *weights, Index pairs, const PostState *state,
                               unsigned prior, FieldPair *partial) {
    __shared__ WidePair warps[threads / 32];
    const auto r = state->point[prior];
    const Index stride = Index(gridDim.x) * blockDim.x;
    WidePair sum{};
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < pairs; i += stride) {
        const auto a = fold(values[i], values[i + 2 * pairs], r);
        const auto b = fold(values[i + pairs], values[i + 3 * pairs], r);
        const auto w = fold(weights[i], weights[i + 2 * pairs], r);
        const auto z = fold(weights[i + pairs], weights[i + 3 * pairs], r);
        values[i] = a;
        values[i + pairs] = b;
        weights[i] = w;
        weights[i + pairs] = z;
        post_accumulate(sum, a, b, w, z);
    }
    const auto part = reduce_pair(block_sum(sum, warps));
    if (!threadIdx.x)
        partial[blockIdx.x] = part;
}

__device__ __forceinline__ void post_draw(ShakeLane &shake, PostState *state, F128 *messages,
                                          unsigned round, FieldPair sum) {
    emit(shake, messages + 2 * round, sum.value, sum.leading);
    const auto r = shake.sample();
    if (!threadIdx.x) {
        state->point[round] = r;
        state->running = add(sum.value, mul(r, add(state->running, add(sum.leading, mul(r, sum.leading)))));
    }
}

__global__ void post_finish(const FieldPair *partial, Index count, const F128 *checks,
                            const BlakeCv *digest, const GkrState *gkr, const F128 *target,
                            const uint8_t *statement, Index statement_bytes, PostState *state,
                            F128 *messages, unsigned round, PostTiming *timing) {
    __shared__ FieldPair warps[threads / 32];
    const auto sum = partial_sum(partial, 0, count, warps);
    __syncthreads();
    if (round == 0) {
        F128 check{};
        for (Index i = threadIdx.x; i < count; i += blockDim.x)
            check = add(check, checks[i]);
        check = block_field_sum({check, {}}, warps).value;
        if (!threadIdx.x) {
            state->running = *target;
            state->valid = (check.lo == target->lo && check.hi == target->hi);
        }
        __syncthreads();
    }
    if (threadIdx.x < 32) {
        ShakeLane shake(round == 0 ? gkr->shake : state->shake);
        if (round == 0) {
            shake.absorb_bytes(statement, statement_bytes);
            shake.absorb_bytes(reinterpret_cast<const uint8_t *>(digest), sizeof(BlakeCv));
            shake.absorb_bytes(reinterpret_cast<const uint8_t *>(target), sizeof(F128));
            shake.absorb_bytes(post_label, sizeof(post_label) - 1);
        }
        post_draw(shake, state, messages, round, sum);
        shake.save_absorbing(state->shake);
        if (timing && !threadIdx.x)
            timing->round_done_ns[round] = diagnostic_stamp(true);
    }
}

template <bool Close>
__global__ void post_axis_tail(const F128 *values, const F128 *weights, unsigned log, unsigned first,
                               F128 *row_scale, PostState *state, F128 *messages, PostTiming *timing) {
    __shared__ F128 v[post_tail_elements], w[post_tail_elements];
    __shared__ WidePair warps[threads / 32];
    const unsigned end = first + log;
    unsigned len = 1u << log;
    for (unsigned i = threadIdx.x; i < len; i += blockDim.x) {
        v[i] = values[i];
        w[i] = weights[i];
    }
    __syncthreads();
    const bool transcript = threadIdx.x < 32;
    ShakeLane shake;
    if (transcript)
        shake = ShakeLane(state->shake);
    for (unsigned round = first; round < end; ++round) {
        const auto r = state->point[round];
        const unsigned half = len / 2;
        for (unsigned i = threadIdx.x; i < half; i += blockDim.x) {
            v[i] = fold(v[i], v[i + half], r);
            w[i] = fold(w[i], w[i + half], r);
        }
        __syncthreads();
        len = half;
        if (len == 1)
            break;
        WidePair sum{};
        for (unsigned i = threadIdx.x; i < len / 2; i += blockDim.x)
            post_accumulate(sum, v[i], v[i + len / 2], w[i], w[i + len / 2]);
        sum = block_sum(sum, warps);
        if (transcript) {
            post_draw(shake, state, messages, round + 1, reduce_pair(sum));
            if (timing && !threadIdx.x)
                timing->round_done_ns[round + 1] = diagnostic_stamp(true);
        }
        __syncthreads();
    }
    if (transcript) {
        if (!threadIdx.x) {
            const auto expected = mul(w[0], v[0]);
            state->valid &= expected.lo == state->running.lo && expected.hi == state->running.hi;
            if constexpr (Close) {
                state->evaluation = v[0];
                messages[2 * end] = v[0];
            } else {
                *row_scale = w[0];
            }
        }
        if constexpr (Close) {
            shake.absorb_bytes(reinterpret_cast<const uint8_t *>(v), sizeof(F128));
            shake.save(state->shake);
            if (timing && !threadIdx.x)
                timing->finish_ns = diagnostic_stamp(true);
        } else {
            shake.save_absorbing(state->shake);
        }
    }
}

} // namespace bitz_cuda
