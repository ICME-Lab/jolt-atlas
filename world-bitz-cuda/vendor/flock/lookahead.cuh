#pragma once

// Adapted from Flock at 01bb0d458ce0c2bfcaa7ea341bea7334899675e9.
// zerocheck_tail.cuh: zt_fold_elem2, zt_accum_quad. prove_ffi.cu: quadratic evaluation.
#include "../../kernels.cuh"

namespace bitz_cuda {

struct RoundPair {
    WidePair current;
    WidePair following[3]; // next message evaluated at the current challenge 0, 1, infinity
};

__device__ __forceinline__ void add_weighted(WidePair& sum, F128 value, F128 leading, F128 eq) {
    f256_xor(sum.value, mul_unreduced_karatsuba(eq, value));
    f256_xor(sum.leading, mul_unreduced_karatsuba(eq, leading));
}

// Flock's eight shared products, with the two endpoints selected as World does.
// The current halves keep separate accumulators because their outer eq weights can differ.
__device__ __forceinline__ void accumulate_quad(WidePair& first, WidePair& second,
    RoundPair& sum, const F128 (&w)[4], const F128 (&x)[4],
    unsigned b, unsigned next_b, F128 e0, F128 e1, F128 next_eq) {
    const F128 wl = add(w[0], w[1]), wr = add(w[2], w[3]);
    const F128 xl = add(x[0], x[1]), xr = add(x[2], x[3]);
    const F128 pl = mul(w[b], x[b]), pr = mul(w[2 + b], x[2 + b]);
    const F128 dl = mul(wl, xl), dr = mul(wr, xr);
    const unsigned other = 2 * next_b + (b ^ 1);
    const F128 pn = mul(w[other], x[other]);
    const F128 d0 = mul(add(w[0], w[2]), add(x[0], x[2]));
    const F128 d1 = mul(add(w[1], w[3]), add(x[1], x[3]));
    const F128 dn = mul(add(wl, wr), add(xl, xr));
    add_weighted(first, pl, dl, e0);
    add_weighted(second, pr, dr, e1);
    const F128 selected = next_b ? pr : pl;
    add_weighted(sum.following[0], b ? pn : selected, d0, next_eq);
    add_weighted(sum.following[1], b ? selected : pn, d1, next_eq);
    add_weighted(sum.following[2], next_b ? dr : dl, dn, next_eq);
}

template<unsigned Pending>
__global__ void lookahead(F128* left, F128* right, const F128* lo, const F128* hi,
    unsigned split, unsigned axis, const GkrState* state, RoundPair* partials) {
    __shared__ WidePair warps[threads / 32];
    const auto eq = weights(lo, hi, split, axis);
    const auto next_eq = weights(lo, hi, split, axis - 1);
    const Index quarter = Index(1) << (axis - 1);
    const Index span = next_eq.width;
    const Index base = Index(blockIdx.x) * span;
    const F128 newer = state->next[axis + 1];
    const F128 older = Pending == 2 ? state->next[axis + 2] : F128{};
    const F128 z = state->point[axis], next_z = state->point[axis - 1];
    const unsigned b = (z.lo | z.hi) == 0, next_b = (next_z.lo | next_z.hi) == 0;
    WidePair first{}, second{};
    RoundPair sum{};
    for (Index k = threadIdx.x; k < span; k += blockDim.x) {
        const Index j = base + k;
        F128 w[4], x[4];
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const Index p = j + quarter * ((i & 1) * 2 + (i >> 1));
            w[i] = fold_quad_element<Pending>(left, p, 4 * quarter, newer, older);
            x[i] = fold_quad_element<Pending>(right, p, 4 * quarter, newer, older);
            left[p] = w[i];
            right[p] = x[i];
        }
        accumulate_quad(first, second, sum, w, x, b, next_b,
                        eq.inner[j & (eq.width - 1)],
                        eq.inner[(j + quarter) & (eq.width - 1)], next_eq.inner[k]);
    }
    first = block_sum(first, warps);
    if (!threadIdx.x) sum.current = weighted(first, eq, base / eq.width);
    __syncthreads();
    second = block_sum(second, warps);
    if (!threadIdx.x) merge(sum.current, weighted(second, eq, (base + quarter) / eq.width));
    __syncthreads();
    #pragma unroll
    for (unsigned slot = 0; slot < 3; ++slot) {
        const auto next = block_sum(sum.following[slot], warps);
        if (!threadIdx.x) sum.following[slot] = weighted(next, next_eq, base / span);
        __syncthreads();
    }
    if (!threadIdx.x) partials[blockIdx.x] = sum;
}

__device__ __forceinline__ WidePair round_slot(const RoundPair& pair, unsigned slot) {
    return slot == 0 ? pair.current : pair.following[slot - 1];
}

__device__ __forceinline__ WidePair sum_slot(const RoundPair* input, Index begin, Index end,
    unsigned slot, WidePair* warps) {
    WidePair sum{};
    for (Index j = begin + threadIdx.x; j < end; j += blockDim.x) {
        merge(sum, round_slot(input[j], slot));
    }
    return block_sum(sum, warps);
}

__global__ void reduce_lookahead(const RoundPair* input, Index size, RoundPair* output) {
    __shared__ WidePair warps[threads / 32];
    const Index begin = Index(blockIdx.x) * tile_limit;
    const Index end = begin + tile_limit < size ? begin + tile_limit : size;
    const unsigned slot = blockIdx.y;
    const auto sum = sum_slot(input, begin, end, slot, warps);
    if (!threadIdx.x) {
        if (slot == 0) output[blockIdx.x].current = sum;
        else output[blockIdx.x].following[slot - 1] = sum;
    }
}

__device__ __forceinline__ F128 await_challenge(F256 a, F256 b, F256 leading, F128 r) {
    const F128 h0 = f256_reduce(a), h1 = f256_reduce(b), hinf = f256_reduce(leading);
    const F128 c1 = add(add(h0, h1), hinf);
    return add(h0, mul(r, add(c1, mul(r, hinf))));
}

__global__ void finish_lookahead(const RoundPair* input, Index count, GkrState* state,
    F128* out, unsigned axis) {
    constexpr unsigned lanes_per_slot = threads / 4;
    __shared__ WidePair warps[threads / 32];
    __shared__ WidePair slots[4];
    const unsigned lane = threadIdx.x & 31;
    const unsigned slot = threadIdx.x / lanes_per_slot;
    const unsigned warp = threadIdx.x / 32;
    WidePair sum{};
    for (Index j = threadIdx.x % lanes_per_slot; j < count; j += lanes_per_slot)
        merge(sum, round_slot(input[j], slot));
    sum = {warp_sum(sum.value), warp_sum(sum.leading)};
    if (!lane) warps[warp] = sum;
    __syncthreads();
    if (threadIdx.x % lanes_per_slot == 0) {
        sum = warps[warp];
        #pragma unroll
        for (unsigned i = 1; i < lanes_per_slot / 32; ++i) merge(sum, warps[warp + i]);
        slots[slot] = sum;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        ShakeLane shake(state->shake);
        F128 scale = state->equality;
        emit_sums(shake, out, slots[0], scale);
        const F128 r = shake.sample();
        scale = mul(scale, add({1, 0}, add(r, state->point[axis])));
        F128 value{}, leading{};
        if (threadIdx.x == 0)
            value = mul(scale, await_challenge(slots[1].value, slots[2].value,
                                               slots[3].value, r));
        if (threadIdx.x == 1)
            leading = mul(scale, await_challenge(slots[1].leading, slots[2].leading,
                                                 slots[3].leading, r));
        value = {lane_word(value.lo, 0), lane_word(value.hi, 0)};
        leading = {lane_word(leading.lo, 1), lane_word(leading.hi, 1)};
        emit(shake, out + 2, value, leading);
        const F128 next = shake.sample();
        if (!threadIdx.x) {
            state->next[axis] = r;
            state->next[axis - 1] = next;
            state->equality = mul(scale, add({1, 0}, add(next, state->point[axis - 1])));
        }
        shake.save(state->shake);
    }
}

} // namespace bitz_cuda
