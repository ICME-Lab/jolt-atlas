#pragma once

#include "post_blake3.cuh"

namespace bitz_cuda {

constexpr unsigned post_packed_rounds = 5;
constexpr unsigned post_tile_log = 5;
constexpr unsigned post_tile = 1u << post_tile_log;
constexpr unsigned post_tail_elements = 512;
static __device__ __constant__ uint8_t post_label[] = "bitz/pcs/inner-product-sumcheck/v2";

__global__ void post_start_timing(PostTiming *timing) {
    timing->start_ns = diagnostic_stamp(true);
}

__device__ __forceinline__ Index post_reverse(Index i, unsigned width) {
    return width ? __brevll(i) >> (64 - width) : 0;
}

__global__ void post_copy_factors(const F128 *input, F128 *output, unsigned log) {
    const Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < (Index(1) << log))
        output[post_reverse(i, log)] = input[i];
}

__global__ void post_fold_factor(F128 *x, Index half, const PostState *state, unsigned round) {
    const Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < half)
        x[i] = fold(x[i], x[i + half], state->point[round]);
}

__global__ void post_fold_adjacent(const F128 *input, F128 *output, Index half, const PostState *state,
                                   unsigned round) {
    const Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < half)
        output[i] = fold(input[2 * i], input[2 * i + 1], state->point[round]);
}

// The bit at group*8 + b has the multilinear interpolation weight for that
// Boolean index. Generate the 8 singleton weights once per group and build
// every subset sum in shared memory.
template <unsigned Fixed> __global__ void post_tables(const PostState *state, F128 *tables) {
    constexpr unsigned width = (1u << Fixed) < 8 ? (1u << Fixed) : 8;
    __shared__ F128 singleton[8];
    const unsigned digit = threadIdx.x;
    if (digit < width) {
        const unsigned bit = blockIdx.x * 8 + digit;
        F128 weight{1, 0};
#pragma unroll
        for (unsigned i = 0; i < Fixed; ++i) {
            auto r = state->point[i];
            if (!(bit & (1u << i)))
                r = add({1, 0}, r);
            weight = mul(weight, r);
        }
        singleton[digit] = weight;
    }
    __syncthreads();
    F128 value{};
#pragma unroll
    for (unsigned i = 0; i < width; ++i)
        if (digit & (1u << i))
            value = add(value, singleton[i]);
    tables[blockIdx.x * 256 + digit] = value;
}

template <unsigned Fixed> __device__ __forceinline__ F128 post_lookup(const F128 *table, uint32_t bits) {
    constexpr unsigned bytes = (1u << Fixed) <= 8 ? 1 : (1u << Fixed) / 8;
    F128 result{};
#pragma unroll
    for (unsigned i = 0; i < bytes; ++i)
        result = add(result, table[256 * i + ((bits >> (8 * i)) & 255)]);
    return result;
}

__device__ __forceinline__ F128 post_mask_sum(F128 value, unsigned mask) {
    return {warp_xor(value.lo, mask), warp_xor(value.hi, mask)};
}

__device__ __forceinline__ F256 post_warp_sum(F256 value, unsigned mask) {
    return {warp_xor(value.r0, mask), warp_xor(value.r1, mask), warp_xor(value.r2, mask),
            warp_xor(value.r3, mask)};
}

__device__ __forceinline__ void post_accumulate(WidePair &sum, F128 v0, F128 delta, F128 w0, F128 dw) {
    f256_xor(sum.value, mul_unreduced_karatsuba(v0, w0));
    f256_xor(sum.leading, mul_unreduced_karatsuba(delta, dw));
}

template <unsigned Fixed>
__global__ void post_packed(const uint32_t *bits, const F128 *lut, const F128 *rows, const F128 *cols,
                            unsigned row_log, Index pairs, FieldPair *partial, F128 *checks) {
    constexpr unsigned groups = Fixed <= 3 ? 1 : 1u << (Fixed - 3);
    constexpr unsigned digits = Fixed >= 3 ? 256 : 1u << (1u << Fixed);
    __shared__ F128 table[Fixed ? groups * 256 : 1];
    __shared__ FieldPair warps[threads / 32];
    if constexpr (Fixed != 0) {
        for (unsigned i = threadIdx.x; i < groups * digits; i += threads)
            table[(i / digits) * 256 + i % digits] = lut[(i / digits) * 256 + i % digits];
        __syncthreads();
    }
    const unsigned lane = threadIdx.x & 31;
    const unsigned subgroup = min(32u, 1u << (row_log - 1));
    const unsigned first_lane = lane & ~(subgroup - 1);
    const unsigned mask = unsigned(((Index(1) << subgroup) - 1) << first_lane);
    const Index stride = Index(gridDim.x) * blockDim.x;
    const Index row_mask = (Index(1) << row_log) - 1;
    FieldPair block{};
    F128 check{};
    for (Index j = Index(blockIdx.x) * blockDim.x + threadIdx.x; j < pairs; j += stride) {
        const Index offset = j << (Fixed + 1);
        constexpr unsigned part = (1u << (1u << Fixed)) - 1;
        const unsigned word = bits[offset >> 5] >> (offset & 31);
        const unsigned lo = word & part, hi = (word >> (1u << Fixed)) & part;
        const Index i = (2 * j) & row_mask;
        const auto w0 = rows[i], w1 = rows[i + 1];
        const auto dw = add(w0, w1);
        WidePair sum{};
        F128 a{}, b{}, target{};
        F128 a_linear{}, b_linear{};
        if constexpr (Fixed <= 1) {
            const unsigned delta = lo ^ hi;
            a = post_mask_sum((lo & 1u) ? w0 : F128{}, mask);
            b = post_mask_sum((delta & 1u) ? dw : F128{}, mask);
            if constexpr (Fixed == 0) {
                target = add(a, post_mask_sum(hi ? w1 : F128{}, mask));
            } else {
                a_linear = post_mask_sum((lo == 1 || lo == 2) ? w0 : F128{}, mask);
                b_linear = post_mask_sum((delta == 1 || delta == 2) ? dw : F128{}, mask);
            }
        } else {
            post_accumulate(sum, post_lookup<Fixed>(table, lo), post_lookup<Fixed>(table, lo ^ hi), w0, dw);
            sum = {post_warp_sum(sum.value, mask), post_warp_sum(sum.leading, mask)};
        }
        if (lane == first_lane) {
            if constexpr (Fixed == 1) {
                const auto challenge = table[2];
                a = add(a, mul(challenge, a_linear));
                b = add(b, mul(challenge, b_linear));
            } else if constexpr (Fixed > 1) {
                const auto reduced = reduce_pair(sum);
                a = reduced.value;
                b = reduced.leading;
            }
            const auto column = cols[(2 * j) >> row_log];
            merge(block, {mul(a, column), mul(b, column)});
            if constexpr (Fixed == 0)
                check = add(check, mul(target, column));
        }
    }
    block = block_field_sum(block, warps);
    if (!threadIdx.x)
        partial[blockIdx.x] = block;
    if constexpr (Fixed == 0) {
        __syncthreads();
        const auto total = block_field_sum({check, {}}, warps);
        if (!threadIdx.x)
            checks[blockIdx.x] = total.value;
    }
}

// Read adjacent packed groups, calculate round six, and write the bit-reversed
// value layout in the same CTA. The shared tile transposes the low and high
// five index bits; reversion within each group is a lane permutation.
__global__ void post_materialize(const uint32_t *bits, const F128 *lut, F128 *values, const F128 *rows,
                                 const F128 *cols, unsigned row_log, unsigned col_log, FieldPair *partial) {
    __shared__ F128 table[4 * 256];
    __shared__ F128 tile[post_tile][post_tile + 1];
    __shared__ FieldPair warps[threads / 32];
    for (unsigned i = threadIdx.x; i < 4 * 256; i += threads)
        table[i] = lut[i];
    __syncthreads();
    const unsigned log = row_log + col_log, mid_bits = log - 2 * post_tile_log;
    const Index tiles = Index(1) << mid_bits, row_mask = (Index(1) << row_log) - 1;
    const unsigned lane = threadIdx.x & 31;
    FieldPair all{};
    for (Index mid = blockIdx.x; mid < tiles; mid += gridDim.x) {
        for (unsigned j = threadIdx.x; j < post_tile * post_tile; j += threads) {
            const unsigned hi = j >> post_tile_log, lo = j & (post_tile - 1);
            const Index logical = (Index(hi) << (log - post_tile_log)) | (mid << post_tile_log) | lo;
            tile[hi][lo] = post_lookup<5>(table, bits[logical]);
        }
        __syncthreads();
        const Index middle = post_reverse(mid, mid_bits) << post_tile_log;
        for (unsigned j = threadIdx.x; j < post_tile * post_tile; j += threads) {
            const unsigned lo = j >> post_tile_log;
            const unsigned hi = unsigned(post_reverse(lane, post_tile_log));
            const auto value = tile[hi][lo];
            const Index dest = (post_reverse(lo, post_tile_log) << (log - post_tile_log)) | middle | lane;
            values[dest] = value;
            if (!(lo & 1)) {
                const Index logical = (Index(hi) << (log - post_tile_log)) | (mid << post_tile_log) | lo;
                const Index rp = logical & row_mask;
                const auto column = cols[logical >> row_log];
                WidePair term{};
                post_accumulate(term, value, add(value, tile[hi][lo + 1]), column, column);
                term = {warp_sum(term.value), warp_sum(term.leading)};
                if (!lane) {
                    const auto w = rows[rp];
                    const auto coef = reduce_pair(term);
                    merge(all, {mul(w, coef.value), mul(add(w, rows[rp + 1]), coef.leading)});
                }
            }
        }
        __syncthreads();
    }
    const auto total = block_field_sum(all, warps);
    if (!threadIdx.x)
        partial[blockIdx.x] = total;
}

__global__ void post_dense(F128 *values, const F128 *rows, const F128 *cols, Index pairs, unsigned row_log,
                           unsigned col_log, const PostState *state, unsigned round, FieldPair *partial) {
    __shared__ FieldPair warps[threads / 32];
    __shared__ WidePair wide_warps[threads / 32];
    const auto r = state->point[round - 1];
    const Index col_mask = (Index(1) << col_log) - 1;
    const Index stride = Index(gridDim.x) * blockDim.x;
    FieldPair all{};
    WidePair wide{};
    for (Index j = Index(blockIdx.x) * blockDim.x + threadIdx.x; j < pairs; j += stride) {
        const auto a = fold(values[j], values[j + 2 * pairs], r);
        const auto b = fold(values[j + pairs], values[j + 3 * pairs], r);
        values[j] = a;
        values[j + pairs] = b;
        if (row_log) {
            const auto c = cols[j & col_mask];
            WidePair local{};
            post_accumulate(local, a, add(a, b), c, c);
            local = {warp_sum(local.value), warp_sum(local.leading)};
            if (!(threadIdx.x & 31)) {
                const Index row = j >> col_log;
                const auto reduced = reduce_pair(local);
                const auto w = rows[row];
                merge(all, {mul(w, reduced.value),
                            mul(add(w, rows[row + (Index(1) << (row_log - 1))]), reduced.leading)});
            }
        } else {
            const auto w = cols[j];
            post_accumulate(wide, a, add(a, b), w, add(w, cols[j + pairs]));
        }
    }
    if (!row_log) {
        wide = block_sum(wide, wide_warps);
        if (!threadIdx.x) {
            const auto pair = reduce_pair(wide);
            partial[blockIdx.x] = {mul(rows[0], pair.value), mul(rows[0], pair.leading)};
        }
    } else {
        const auto total = block_field_sum(all, warps);
        if (!threadIdx.x)
            partial[blockIdx.x] = total;
    }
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
        if (timing && !threadIdx.x) timing->round_done_ns[round] = diagnostic_stamp(true);
    }
}

__global__ void post_tail(const F128 *values, const F128 *rows, const F128 *cols, unsigned row_log,
                          unsigned col_log, unsigned first, PostState *state, F128 *messages, PostTiming *timing) {
    __shared__ F128 local[post_tail_elements], row[post_tail_elements], col[post_tail_elements];
    __shared__ WidePair warps[threads / 32];
    const unsigned end = first + row_log + col_log;
    if (timing && !threadIdx.x) timing->tail_index = first + 1;
    unsigned len = 1u << (row_log + col_log);
    for (unsigned j = threadIdx.x; j < len; j += blockDim.x)
        local[j] = values[j];
    for (unsigned j = threadIdx.x; j < (1u << row_log); j += blockDim.x)
        row[j] = rows[j];
    for (unsigned j = threadIdx.x; j < (1u << col_log); j += blockDim.x)
        col[j] = cols[j];
    __syncthreads();
    const bool transcript = threadIdx.x < 32;
    ShakeLane shake;
    if (transcript)
        shake = ShakeLane(state->shake);
    for (unsigned round = first; round < end; ++round) {
        const auto r = state->point[round];
        const unsigned half = len / 2;
        for (unsigned j = threadIdx.x; j < half; j += blockDim.x)
            local[j] = fold(local[j], local[j + half], r);
        const bool bind_row = row_log != 0;
        auto *weights = bind_row ? row : col;
        if (bind_row)
            --row_log;
        else
            --col_log;
        const unsigned weight_half = 1u << (bind_row ? row_log : col_log);
        for (unsigned j = threadIdx.x; j < weight_half; j += blockDim.x)
            weights[j] = fold(weights[j], weights[j + weight_half], r);
        __syncthreads();
        len = half;
        if (len == 1)
            break;
        WidePair sum{};
        const unsigned mask = (1u << col_log) - 1;
        for (unsigned j = threadIdx.x; j < len / 2; j += blockDim.x) {
            const unsigned b = j + len / 2;
            const auto a0 = mul(row[j >> col_log], col[j & mask]);
            const auto a1 = mul(row[b >> col_log], col[b & mask]);
            post_accumulate(sum, local[j], add(local[j], local[b]), a0, add(a0, a1));
        }
        sum = block_sum(sum, warps);
        if (transcript) {
            post_draw(shake, state, messages, round + 1, reduce_pair(sum));
            if (timing && !threadIdx.x) timing->round_done_ns[round + 1] = diagnostic_stamp(true);
        }
        __syncthreads();
    }
    if (transcript) {
        const auto wv = mul(mul(row[0], col[0]), local[0]);
        if (!threadIdx.x) {
            state->valid &= (wv.lo == state->running.lo && wv.hi == state->running.hi);
            state->evaluation = local[0];
            messages[2 * end] = local[0];
        }
        shake.absorb_bytes(reinterpret_cast<const uint8_t *>(local), sizeof(F128));
        shake.save(state->shake);
        if (timing && !threadIdx.x) timing->finish_ns = diagnostic_stamp(true);
    }
}

} // namespace bitz_cuda
