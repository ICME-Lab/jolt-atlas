#pragma once

// Adapted from Flock at 01bb0d458ce0c2bfcaa7ea341bea7334899675e9.
// zerocheck_tail.cuh: zt_fold_elem2, zt_accum_quad. prove_ffi.cu: quadratic evaluation.
#include "../../kernels.cuh"

namespace bitz_cuda {

__device__ __forceinline__ void publish(WidePair* warps, F128 value, F128 leading, F128 eq) {
    const WidePair sum{warp_sum(mul_unreduced_karatsuba(eq, value)),
                       warp_sum(mul_unreduced_karatsuba(eq, leading))};
    if ((threadIdx.x & 31) == 0) warps[threadIdx.x / 32] = sum;
}

// Flock's eight shared products, with the two endpoints selected as World does.
// The current halves keep separate accumulators because their outer eq weights can differ.
__device__ __forceinline__ void accumulate_quad(WidePair (&warps)[5][threads / 32],
    const F128 (&w)[4], const F128 (&x)[4],
    unsigned b, unsigned next_b, F128 e0, F128 e1, F128 next_eq) {
    const F128 wl = add(w[0], w[1]), wr = add(w[2], w[3]);
    const F128 xl = add(x[0], x[1]), xr = add(x[2], x[3]);
    const F128 pl = b ? mul(w[1], x[1]) : mul(w[0], x[0]);
    const F128 pr = b ? mul(w[3], x[3]) : mul(w[2], x[2]);
    const F128 dl = mul(wl, xl), dr = mul(wr, xr);
    const F128 pn = next_b ? (b ? mul(w[2], x[2]) : mul(w[3], x[3]))
                           : (b ? mul(w[0], x[0]) : mul(w[1], x[1]));
    const F128 d0 = mul(add(w[0], w[2]), add(x[0], x[2]));
    const F128 d1 = mul(add(w[1], w[3]), add(x[1], x[3]));
    const F128 dn = mul(add(wl, wr), add(xl, xr));
    publish(warps[0], pl, dl, e0);
    publish(warps[1], pr, dr, e1);
    const F128 selected = next_b ? pr : pl;
    publish(warps[2], b ? pn : selected, d0, next_eq);
    publish(warps[3], b ? selected : pn, d1, next_eq);
    publish(warps[4], next_b ? dr : dl, dn, next_eq);
}

template<unsigned Pending>
__global__ void lookahead(F128* left, F128* right, const F128* lo, const F128* hi,
    unsigned split, unsigned axis, const GkrState* state, FieldPair* partials) {
    __shared__ WidePair warps[5][threads / 32];
    const auto eq = weights(lo, hi, split, axis);
    const auto next_eq = weights(lo, hi, split, axis - 1);
    const Index quarter = Index(1) << (axis - 1);
    const Index span = next_eq.width < threads ? next_eq.width : threads;
    const Index base = Index(blockIdx.x) * span;
    const F128 newer = state->next[axis + 1];
    const F128 older = Pending == 2 ? state->next[axis + 2] : F128{};
    const F128 z = state->point[axis], next_z = state->point[axis - 1];
    const unsigned b = (z.lo | z.hi) == 0, next_b = (next_z.lo | next_z.hi) == 0;
    const Index j = base + (threadIdx.x & (span - 1));
    F128 w[4]{}, x[4]{};
    if (threadIdx.x < span) {
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const Index p = j + quarter * ((i & 1) * 2 + (i >> 1));
            w[i] = fold_quad_element<Pending>(left, p, 4 * quarter, newer, older);
            x[i] = fold_quad_element<Pending>(right, p, 4 * quarter, newer, older);
            left[p] = w[i];
            right[p] = x[i];
        }
    }
    accumulate_quad(warps, w, x, b, next_b, eq.inner[j & (eq.width - 1)],
                    eq.inner[(j + quarter) & (eq.width - 1)],
                    next_eq.inner[j & (next_eq.width - 1)]);

    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    __syncthreads();
    if (!warp) {
        FieldPair value{};
        if (lane < 5) {
            WidePair total{};
            #pragma unroll
            for (unsigned i = 0; i < threads / 32; ++i) merge(total, warps[lane][i]);
            const auto& factor = lane < 2 ? eq : next_eq;
            const Index position = base + (lane == 1 ? quarter : 0);
            value = weighted(total, factor, position / factor.width);
        }
        const FieldPair second{
            {lane_word(value.value.lo, 1), lane_word(value.value.hi, 1)},
            {lane_word(value.leading.lo, 1), lane_word(value.leading.hi, 1)}};
        if (!lane) {
            merge(value, second);
            partials[blockIdx.x] = value;
        }
        if (lane >= 2 && lane < 5)
            partials[Index(lane - 1) * gridDim.x + blockIdx.x] = value;
    }
}

__global__ void reduce_lookahead(const FieldPair* input, Index size, FieldPair* output) {
    __shared__ FieldPair warps[threads / 32];
    const Index begin = Index(blockIdx.x) * reduce_tile;
    const Index end = begin + reduce_tile < size ? begin + reduce_tile : size;
    const unsigned slot = blockIdx.y;
    const auto sum = partial_sum(input + slot * size, begin, end, warps);
    if (!threadIdx.x) output[Index(slot) * gridDim.x + blockIdx.x] = sum;
}

__device__ __forceinline__ F128 await_challenge(F128 h0, F128 h1, F128 hinf, F128 r) {
    const F128 c1 = add(add(h0, h1), hinf);
    return add(h0, mul(r, add(c1, mul(r, hinf))));
}

__global__ void finish_lookahead(const FieldPair* input, Index count, GkrState* state,
    F128* out, unsigned axis, GkrTiming* timing) {
    const auto reduction = diagnostic_stamp(timing);
    constexpr unsigned lanes_per_slot = threads / 4;
    __shared__ FieldPair warps[threads / 32];
    __shared__ FieldPair slots[4];
    const unsigned lane = threadIdx.x & 31;
    const unsigned slot = threadIdx.x / lanes_per_slot;
    const unsigned warp = threadIdx.x / 32;
    FieldPair sum{};
    for (Index j = threadIdx.x % lanes_per_slot; j < count; j += lanes_per_slot)
        merge(sum, input[Index(slot) * count + j]);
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
        diagnostic_add(timing ? &timing->finish_reduce_ns : nullptr, reduction);
        ShakeLane shake(state->shake);
        F128 scale = state->equality;
        const auto hash = diagnostic_stamp(timing);
        emit_sums(shake, out, slots[0], scale);
        const F128 r = shake.sample();
        diagnostic_add(timing ? &timing->shake_ns : nullptr, hash);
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
        const auto second_hash = diagnostic_stamp(timing);
        emit(shake, out + 2, value, leading);
        const F128 next = shake.sample();
        diagnostic_add(timing ? &timing->shake_ns : nullptr, second_hash);
        if (!threadIdx.x) {
            state->next[axis] = r;
            state->next[axis - 1] = next;
            state->equality = mul(scale, add({1, 0}, add(next, state->point[axis - 1])));
        }
        shake.save_absorbing(state->shake);
    }
}

} // namespace bitz_cuda
