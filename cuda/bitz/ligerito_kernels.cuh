// Included by ligerito.cu, after the challenger and graph helpers.
namespace bitz_cuda {
namespace {

using Size = uint64_t;
constexpr unsigned max_queries = 1024;
constexpr unsigned max_dimension = 28;

struct Arithmetic {
    F128 lo, quadratic, hi;
};

struct OpeningState {
    ShakeState shake;
    unsigned valid;
    unsigned queries[max_queries];
    F128 point[max_dimension];
    F128 alphas[max_queries];
    F128 fold_point[4];
    F128 glue;
};

__device__ F128 plus(F128 a, F128 b) { return f128_add(a, b); }
__device__ F128 times(F128 a, F128 b) { return ghash_mul_karatsuba(a, b); }
__device__ F128 interpolate(F128 a, F128 b, F128 x) { return plus(a, times(plus(a, b), x)); }

__device__ F128 warp_xor(F128 a) {
    return {__reduce_xor_sync(0xffffffffu, uint32_t(a.lo)) |
                (uint64_t(__reduce_xor_sync(0xffffffffu, uint32_t(a.lo >> 32))) << 32),
            __reduce_xor_sync(0xffffffffu, uint32_t(a.hi)) |
                (uint64_t(__reduce_xor_sync(0xffffffffu, uint32_t(a.hi >> 32))) << 32)};
}

__device__ F128 block_xor(F128 x, F128* temp) {
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = threadIdx.x / 32;
    x = warp_xor(x);
    if (!lane) temp[warp] = x;
    __syncthreads();
    if (!warp) x = warp_xor(lane < blockDim.x / 32 ? temp[lane] : F128{});
    __syncthreads();
    return x;
}

__device__ F128 block_product(F256 x, F128* temporary) {
    const F128 low = block_xor({x.r0, x.r1}, temporary);
    const F128 high = block_xor({x.r2, x.r3}, temporary);
    return threadIdx.x == 0 ? ghash_reduce(low.lo, low.hi, high.lo, high.hi) : F128{};
}

template<class T>
__device__ void absorb(ShakeLane& lane, const T& x) {
    lane.absorb_bytes(reinterpret_cast<const uint8_t*>(&x), sizeof(x));
}

__device__ void vector_header(ShakeLane& lane, uint64_t count) {
    constexpr char label[] = "pcs/flock/sample-vector/v1";
    lane.absorb_bytes(reinterpret_cast<const uint8_t*>(label), sizeof(label) - 1);
    absorb(lane, count);
}

__device__ void observe_root(ShakeLane& lane, BlakeCv hash) {
    const uint32_t length = sizeof(hash);
    absorb(lane, length);
    absorb(lane, hash);
}

__global__ void open_begin(OpeningState* state, const RingState* ring, const BlakeCv* root,
                            BlakeCv* roots) {
    auto lane = resume(ring->shake);
    constexpr char label[] = "flock-ligerito-basis-v0";
    lane.absorb_bytes(reinterpret_cast<const uint8_t*>(label), sizeof(label) - 1);
    absorb(lane, ring->target);
    observe_root(lane, *root);
    lane.save(state->shake);
    if (!threadIdx.x) {
        state->valid = ring->valid;
        *roots = *root;
    }
}

__global__ void sample_fold(OpeningState* state, const LigeritoGrind* grind, unsigned index) {
    auto lane = resume(state->shake);
    const F128 x = lane.sample();
    lane.save(state->shake);
    if (!threadIdx.x) {
        state->valid &= grind->valid;
        state->fold_point[index] = x;
    }
}

template<bool Fold, bool Eval>
__global__ void partial_message(const F128* f, const F128* b, F128* next_f, F128* next_b,
                                Size length, const OpeningState* state, unsigned fold_index,
                                Arithmetic* partial) {
    const Size index = Size(blockIdx.x) * blockDim.x + threadIdx.x;
    const Size stride = Size(gridDim.x) * blockDim.x;
    const F128 challenge = Fold ? state->fold_point[fold_index] : F128{};
    F256 lo{}, quadratic{}, hi{};
    for (Size i = index; i < length / (Fold ? 4 : 2); i += stride) {
        F128 f0, f1, b0, b1;
        if constexpr (Fold) {
            f0 = interpolate(f[4*i], f[4*i+1], challenge);
            f1 = interpolate(f[4*i+2], f[4*i+3], challenge);
            b0 = interpolate(b[4*i], b[4*i+1], challenge);
            b1 = interpolate(b[4*i+2], b[4*i+3], challenge);
            next_f[2*i] = f0;
            next_f[2*i+1] = f1;
            next_b[2*i] = b0;
            next_b[2*i+1] = b1;
        } else {
            f0 = f[2*i];
            f1 = f[2*i+1];
            b0 = b[2*i];
            b1 = b[2*i+1];
        }
        f256_xor(lo, mul_unreduced_karatsuba(f0, b0));
        f256_xor(quadratic, mul_unreduced_karatsuba(plus(f0, f1), plus(b0, b1)));
        if constexpr (Eval) f256_xor(hi, mul_unreduced_karatsuba(f1, b1));
    }
    __shared__ F128 temporary[block_threads / 32];
    Arithmetic result{block_product(lo, temporary),
                      block_product(quadratic, temporary), {}};
    if constexpr (Eval) result.hi = block_product(hi, temporary);
    if (!threadIdx.x) partial[blockIdx.x] = result;
}

template<bool Eval, bool Glue>
__global__ void finish_message(OpeningState* state, const Arithmetic* partial, unsigned count,
                               F128* message, F128* evaluation) {
    Arithmetic acc{};
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
        acc.lo = plus(acc.lo, partial[i].lo);
        acc.quadratic = plus(acc.quadratic, partial[i].quadratic);
        if constexpr (Eval) acc.hi = plus(acc.hi, partial[i].hi);
    }
    __shared__ F128 temporary[block_threads / 32];
    acc.lo = block_xor(acc.lo, temporary);
    acc.quadratic = block_xor(acc.quadratic, temporary);
    if constexpr (Eval) acc.hi = block_xor(acc.hi, temporary);
    if (threadIdx.x >= 32) return;
    auto lane = resume(state->shake);
    if constexpr (Eval) absorb(lane, plus(acc.lo, acc.hi));
    lane.absorb(acc.lo, acc.quadratic);
    if constexpr (Glue) {
        const F128 beta = lane.sample();
        if (!threadIdx.x) state->glue = beta;
    }
    lane.save(state->shake);
    if (!threadIdx.x) {
        message[0] = acc.lo;
        message[1] = acc.quadratic;
        if constexpr (Eval) *evaluation = plus(acc.lo, acc.hi);
    }
}

__global__ void update_basis(F128* basis, const F128* introduced, Size size,
                             const OpeningState* state) {
    const Size i = Size(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size) basis[i] = plus(basis[i], times(state->glue, introduced[i]));
}

__device__ F128 eq(const F128* point, unsigned n, unsigned position) {
    F128 out{1, 0};
    for (unsigned j = 0; j < n; ++j)
        out = times(out, (position >> j) & 1 ? point[j] : plus({1, 0}, point[j]));
    return out;
}

__global__ void sample_ood(OpeningState* state, unsigned dimension) {
    auto lane = resume(state->shake);
    vector_header(lane, dimension);
    for (unsigned j = 0; j < dimension; ++j) {
        const F128 x = lane.sample();
        if (!threadIdx.x) state->point[j] = x;
    }
    lane.save(state->shake);
}

__global__ void eq_halves(F128* lo, F128* hi, const OpeningState* state,
                          unsigned low, unsigned high) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (1u << low)) lo[i] = eq(state->point, low, i);
    if (i < (1u << high)) hi[i] = eq(state->point + low, high, i);
}

__global__ void extend_eq(F128* basis, const F128* lo, const F128* hi,
                          unsigned low, Size size) {
    const Size i = Size(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size) basis[i] = times(lo[i & ((1u << low) - 1)], hi[i >> low]);
}

__global__ void copy_codeword(const F128* f, F128* cw, Size words, Size length) {
    const Size i = Size(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < length) cw[i] = f[i & (words - 1)];
}

__global__ void merkle_leaves(const F128* codeword, BlakeCv* leaves, Size num, unsigned width) {
    const Size i = Size(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num) return;
    const auto* words = reinterpret_cast<const uint32_t*>(codeword + i * width);
    auto cv = blake_iv_cv();
    const unsigned bytes = 16 * width;
    for (unsigned offset = 0; offset < bytes; offset += 64) {
        const unsigned length = min(64u, bytes - offset);
        uint32_t m[16]{};
        for (unsigned j = 0; j < length / 4; ++j) m[j] = words[offset / 4 + j];
        const unsigned flags = (offset == 0 ? chunk_start : 0) |
                               (offset + length == bytes ? chunk_end : 0);
        cv = blake_compress(cv, m, 0, length, flags);
    }
    leaves[i] = cv;
}

__global__ void merkle_parents(const BlakeCv* children, BlakeCv* parents, Size count) {
    const Size i = Size(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) parents[i] = blake_parent_cv(children[2*i], children[2*i+1], blake_iv_cv(), 0);
}

__global__ void commit_root(OpeningState* state, const BlakeCv* node, BlakeCv* record) {
    auto lane = resume(state->shake);
    const auto hash = *node;
    observe_root(lane, hash);
    lane.save(state->shake);
    if (!threadIdx.x) *record = hash;
}

__global__ void sample_queries(OpeningState* state, const LigeritoGrind* grind,
                              unsigned leaves, unsigned count, unsigned alpha_count, bool final) {
    auto lane = resume(state->shake);
    unsigned accepted = 0;
    while (accepted < count) {
        const auto q = unsigned(lane.sample().lo) & (leaves - 1);
        unsigned inserted = 0;
        if (!threadIdx.x) {
            unsigned low = 0, high = accepted;
            while (low < high) {
                const unsigned mid = (low + high) / 2;
                if (state->queries[mid] < q) low = mid + 1;
                else high = mid;
            }
            if (low == accepted || state->queries[low] != q) {
                for (unsigned i = accepted; i > low; --i) state->queries[i] = state->queries[i-1];
                state->queries[low] = q;
                inserted = 1;
            }
        }
        accepted += __shfl_sync(0xffffffffu, inserted, 0);
    }
    if (!final) {
        vector_header(lane, alpha_count);
        for (unsigned j = 0; j < alpha_count; ++j) {
            const F128 x = lane.sample();
            if (!threadIdx.x) state->point[j] = x;
        }
    }
    lane.save(state->shake);
    if (!threadIdx.x) state->valid &= grind->valid;
}

__global__ void gather_rows(const OpeningState* state, const F128* codeword, F128* rows,
                            unsigned width, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count * width) rows[i] = codeword[Size(state->queries[i / width]) * width + i % width];
}

__global__ void gather_path(const OpeningState* state, const BlakeCv* tree, BlakeCv* path,
                            unsigned* path_count, unsigned leaves, unsigned count) {
    __shared__ unsigned active[max_queries];
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x) active[i] = state->queries[i];
    __syncthreads();
    if (threadIdx.x) return;
    unsigned written = 0;
    Size offset = 0;
    for (unsigned length = leaves; length > 1; length >>= 1) {
        unsigned next = 0;
        for (unsigned i = 0; i < count;) {
            const unsigned q = active[i++];
            if (i < count && active[i] == (q ^ 1)) ++i;
            else path[written++] = tree[offset + (q ^ 1)];
            active[next++] = q >> 1;
        }
        count = next;
        offset += length;
    }
    *path_count = written;
}

__global__ void alpha_weights(OpeningState* state, unsigned count, unsigned dimension) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) state->alphas[i] = eq(state->point, dimension, i);
}

// The first eight transpose layers only mix within 256-element windows. Run
// them for windows with queries, then continue with the dense suffix.
__global__ void transpose_prefix(const OpeningState* state, F128* basis, unsigned count,
                                 const F128* twiddles, const int* offsets, int log_leaves) {
    const unsigned slot = blockIdx.x;
    const unsigned begin = state->queries[slot] & ~255u;
    if (slot && (state->queries[slot-1] & ~255u) == begin) return;
    __shared__ F128 values[256];
    const unsigned lane = threadIdx.x;
    unsigned low = slot, high = count;
    const unsigned position = begin + lane;
    while (low < high) {
        const unsigned middle = (low + high) / 2;
        if (state->queries[middle] < position) low = middle + 1;
        else high = middle;
    }
    values[lane] = low < count && state->queries[low] == position ? state->alphas[low] : F128{};
    __syncthreads();
    for (unsigned j = 0; j < 8; ++j) {
        if (lane < 128) {
            const unsigned half = 1u << j;
            const unsigned top = (lane / half) * (2 * half) + lane % half;
            const unsigned bot = top + half;
            const int layer = log_leaves - 1 - j;
            const F128 t = evaluate_ntt_twiddle(twiddles + offsets[layer], layer,
                                               (begin + top) / (2 * half));
            const F128 sum = plus(values[top], values[bot]);
            values[bot] = plus(times(sum, t), values[bot]);
            values[top] = sum;
        }
        __syncthreads();
    }
    basis[position] = values[lane];
}

__global__ void write_alpha(const OpeningState* state, F128* basis, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) basis[state->queries[i]] = state->alphas[i];
}

__global__ void observe_residual(OpeningState* state, const F128* f, F128* output) {
    auto lane = resume(state->shake);
    for (unsigned j = 0; j < 32; ++j) {
        absorb(lane, f[j]);
        if (!threadIdx.x) output[j] = f[j];
    }
    lane.save(state->shake);
}

__global__ void finish_opening(OpeningState* state, unsigned final_alpha_count) {
    auto lane = resume(state->shake);
    vector_header(lane, final_alpha_count);
    for (unsigned j = 0; j <= final_alpha_count; ++j) (void)lane.sample();
    lane.save(state->shake);
}

} // namespace
} // namespace bitz_cuda
