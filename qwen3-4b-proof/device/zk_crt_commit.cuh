#pragma once

// Fused, 100%-coalesced 4-prime 30-bit negacyclic CRT-NTT inner Ajtai commitment
// on GPU for Q64Ext2Profile (p = 2^64 - 59) over GPU-resident signed `int16_t` tables.
//
// Zero intermediate `X_ntt` HBM materialization: each block `(blk, prime)` streams
// `src` rings into 4 KiB shared memory, runs in-place forward negacyclic NTT,
// accumulates against L2-resident `A_ntt[prime][row][col][freq]`, and runs in-place
// inverse negacyclic NTT before writing compact 4-prime residues (`32 MiB` for 2^30 trace).
// Matches `akita_cpu_backend` `SignedBlockPoly` inner commit bit-for-bit.

#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4 {
namespace zk_crt {

constexpr uint64_t Q64_C = 59ULL;
constexpr uint64_t Q64_P = 0xFFFFFFFFFFFFFFC5ULL;       // 2^64 - 59
constexpr uint64_t Q64_HALF_P = 0x7FFFFFFFFFFFFFE2ULL;  // (P - 1) / 2
constexpr uint32_t NUM_PRIMES = 4;

// First four 30-bit NTT-friendly primes (< 2^30, 2048 | (p_i - 1)).
constexpr uint32_t CRT_PRIMES[NUM_PRIMES] = {
    1073707009u,
    1073698817u,
    1073692673u,
    1073682433u,
};
constexpr uint32_t CRT_PRIM_ROOTS[NUM_PRIMES] = {
    23u, 3u, 3u, 5u,
};

// M mod Q64_P where M = prod_{i=0..3} CRT_PRIMES[i] = 1328997303157473428048459464120805377.
constexpr uint64_t CRT_PROD_MOD_Q64 = 0xd7035c80b9ed46c8ULL;

struct PrimeInfo {
    uint32_t value;
    uint64_t reciprocal; // floor(2^64 / p)
};

struct Twiddle {
    uint32_t value;
    uint32_t shoup; // floor((value << 32) / p)
};

struct CrtTable {
    PrimeInfo primes[NUM_PRIMES];
    Twiddle inverses[NUM_PRIMES][NUM_PRIMES]; // inv[i][j] = p_i^{-1} mod p_j for i < j
};

__host__ __device__ __forceinline__ uint64_t mul64_hi(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
    return __umul64hi(a, b);
#else
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
}

__host__ __device__ __forceinline__ uint32_t mod_reduce64(uint64_t x, PrimeInfo p) {
    uint64_t q = mul64_hi(x, p.reciprocal);
    uint64_t r = x - q * static_cast<uint64_t>(p.value);
    if (r >= p.value) r -= p.value;
    if (r >= p.value) r -= p.value;
    return static_cast<uint32_t>(r);
}

__host__ __device__ __forceinline__ uint32_t mod_add(uint32_t a, uint32_t b, uint32_t p) {
    uint32_t s = a + b;
    return s >= p ? s - p : s;
}

__host__ __device__ __forceinline__ uint32_t mod_sub(uint32_t a, uint32_t b, uint32_t p) {
    return a >= b ? a - b : a + p - b;
}

__host__ __device__ __forceinline__ uint32_t mod_mul_twiddle(uint32_t x, Twiddle w, uint32_t p) {
    uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(x) * w.shoup) >> 32);
    uint32_t r = x * w.value - q * p;
    return r >= p ? r - p : r;
}

__host__ __device__ __forceinline__ uint32_t signed_i16_mod_p(int16_t v, uint32_t p) {
    int32_t x = static_cast<int32_t>(v);
    return x < 0 ? static_cast<uint32_t>(static_cast<int64_t>(p) + x) : static_cast<uint32_t>(x);
}

__host__ __device__ __forceinline__ uint32_t q64_centered_mod_p(uint64_t x, PrimeInfo p) {
    if (x > Q64_HALF_P) {
        uint32_t r = mod_reduce64(Q64_P - x, p);
        return r == 0u ? 0u : (p.value - r);
    }
    return mod_reduce64(x, p);
}

__host__ __device__ __forceinline__ uint64_t q64_mul_u32_add_u32(
    uint64_t v,
    uint32_t m,
    uint32_t addend
) {
    uint64_t lo = v * static_cast<uint64_t>(m);
    uint64_t hi = mul64_hi(v, static_cast<uint64_t>(m));
    uint64_t lo2 = lo + static_cast<uint64_t>(addend);
    hi += (lo2 < lo) ? 1ULL : 0ULL;
    uint64_t corr = hi * Q64_C;
    uint64_t s = lo2 + corr;
    if (s < lo2) s += Q64_C;
    if (s >= Q64_P) s -= Q64_P;
    return s;
}

__host__ __device__ __forceinline__ uint64_t q64_sub(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (a + (Q64_P - b));
}

__host__ __device__ __forceinline__ uint64_t q64_crt_reconstruct(
    uint32_t (&digits)[NUM_PRIMES],
    const CrtTable& crt
) {
#ifdef __CUDACC__
#pragma unroll
#endif
    for (uint32_t i = 0; i < NUM_PRIMES; ++i) {
#ifdef __CUDACC__
#pragma unroll
#endif
        for (uint32_t j = i + 1; j < NUM_PRIMES; ++j) {
            uint32_t pj = crt.primes[j].value;
            uint32_t di = digits[i] >= pj ? digits[i] - pj : digits[i];
            uint32_t diff = mod_sub(digits[j], di, pj);
            digits[j] = mod_mul_twiddle(diff, crt.inverses[i][j], pj);
        }
    }
    bool negative = false;
#ifdef __CUDACC__
#pragma unroll
#endif
    for (uint32_t i = 0; i < NUM_PRIMES; ++i) {
        uint32_t pi = crt.primes[i].value;
        uint32_t di = digits[i];
        negative = (di == pi / 2) ? negative : (di > pi / 2);
    }
    uint64_t val = 0ULL;
#ifdef __CUDACC__
#pragma unroll
#endif
    for (int i = static_cast<int>(NUM_PRIMES) - 1; i >= 0; --i) {
        val = q64_mul_u32_add_u32(val, crt.primes[i].value, digits[i]);
    }
    if (negative) {
        val = q64_sub(val, CRT_PROD_MOD_Q64);
    }
    return val;
}

inline uint32_t mod_pow32(uint32_t base, uint32_t exp, uint32_t p) {
    uint64_t res = 1;
    uint64_t cur = base % p;
    while (exp > 0) {
        if (exp & 1u) res = (res * cur) % p;
        cur = (cur * cur) % p;
        exp >>= 1;
    }
    return static_cast<uint32_t>(res);
}

inline Twiddle make_twiddle(uint32_t value, uint32_t p) {
    uint32_t shoup = static_cast<uint32_t>((static_cast<uint64_t>(value) << 32) / p);
    return {value, shoup};
}

inline PrimeInfo make_prime_info(uint32_t p) {
    unsigned __int128 two64 = static_cast<unsigned __int128>(1) << 64;
    return {p, static_cast<uint64_t>(two64 / p)};
}

inline CrtTable make_crt_table() {
    CrtTable tbl{};
    for (uint32_t i = 0; i < NUM_PRIMES; ++i) {
        tbl.primes[i] = make_prime_info(CRT_PRIMES[i]);
    }
    for (uint32_t i = 0; i < NUM_PRIMES; ++i) {
        for (uint32_t j = i + 1; j < NUM_PRIMES; ++j) {
            uint32_t pj = CRT_PRIMES[j];
            uint32_t inv = mod_pow32(CRT_PRIMES[i] % pj, pj - 2, pj);
            tbl.inverses[i][j] = make_twiddle(inv, pj);
        }
    }
    return tbl;
}

inline uint32_t bit_reverse(uint32_t x, uint32_t bits) {
    uint32_t r = 0;
    for (uint32_t i = 0; i < bits; ++i) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

inline void build_negacyclic_tables(
    uint32_t prime_idx,
    uint32_t ring_d,
    Twiddle* fwd_out,
    Twiddle* inv_out,
    Twiddle* n_inv_out
) {
    uint32_t p = CRT_PRIMES[prime_idx];
    uint32_t g = CRT_PRIM_ROOTS[prime_idx];
    uint32_t log_d = 0;
    while ((1u << log_d) < ring_d) ++log_d;
    uint32_t psi = mod_pow32(g, (p - 1u) / (2u * ring_d), p);
    uint32_t psi_inv = mod_pow32(psi, p - 2u, p);
    for (uint32_t i = 0; i < ring_d; ++i) {
        uint32_t br = bit_reverse(i, log_d);
        fwd_out[i] = make_twiddle(mod_pow32(psi, br, p), p);
        inv_out[i] = make_twiddle(mod_pow32(psi_inv, br, p), p);
    }
    *n_inv_out = make_twiddle(mod_pow32(ring_d, p - 2u, p), p);
}

__device__ __forceinline__ void device_ntt_forward_smem(
    uint32_t* s,
    uint32_t ring_d,
    const Twiddle* fwd,
    uint32_t p
) {
    const uint32_t tid = threadIdx.x;
    uint32_t t = ring_d;
    for (uint32_t m = 1; m < ring_d; m <<= 1) {
        t >>= 1;
        uint32_t i = tid / t;
        uint32_t off = tid - i * t;
        uint32_t j = 2u * i * t + off;
        Twiddle w = fwd[m + i];
        uint32_t u = s[j];
        uint32_t v = mod_mul_twiddle(s[j + t], w, p);
        s[j] = mod_add(u, v, p);
        s[j + t] = mod_sub(u, v, p);
        __syncthreads();
    }
}

__device__ __forceinline__ void device_ntt_inverse_smem(
    uint32_t* s,
    uint32_t ring_d,
    const Twiddle* inv,
    Twiddle n_inv,
    uint32_t p
) {
    const uint32_t tid = threadIdx.x;
    uint32_t t = 1;
    for (uint32_t m = ring_d; m > 1; m >>= 1) {
        uint32_t h = m >> 1;
        uint32_t i = tid / t;
        uint32_t off = tid - i * t;
        uint32_t j = 2u * i * t + off;
        Twiddle w = inv[h + i];
        uint32_t u = s[j];
        uint32_t v = s[j + t];
        s[j] = mod_add(u, v, p);
        s[j + t] = mod_mul_twiddle(mod_sub(u, v, p), w, p);
        __syncthreads();
        t <<= 1;
    }
    s[tid] = mod_mul_twiddle(s[tid], n_inv, p);
    s[tid + (ring_d >> 1)] = mod_mul_twiddle(s[tid + (ring_d >> 1)], n_inv, p);
    __syncthreads();
}

// 100%-coalesced matrix NTT preparation:
// Transforms canonical row-major Q64 A[row][col][coeff] -> A_ntt[prime][col][row][freq].
// Storing `row` inner to `col` and `freq` innermost keeps all `n_a` rows for a given `col`
// contiguous in L2 cache and 100%-coalesced across threads `tid = freq`!
// Grid: (n_a * row_width, NUM_PRIMES), Block: (ring_d / 2).
__global__ void kernel_prepare_matrix_q64_coalesced(
    const uint64_t* __restrict__ mat_raw,
    uint32_t* __restrict__ mat_ntt,
    const Twiddle* __restrict__ fwd_tables,
    CrtTable crt,
    uint32_t ring_d,
    uint32_t n_a,
    uint32_t row_width
) {
    extern __shared__ uint32_t smem[];
    const uint32_t rc = blockIdx.x;
    const uint32_t prime_idx = blockIdx.y;
    const uint32_t row = rc / row_width;
    const uint32_t col = rc - row * row_width;
    const uint32_t tid = threadIdx.x;
    const uint32_t half = ring_d >> 1;

    const PrimeInfo p = crt.primes[prime_idx];
    const size_t base = static_cast<size_t>(rc) * ring_d;
    smem[tid] = q64_centered_mod_p(mat_raw[base + tid], p);
    smem[tid + half] = q64_centered_mod_p(mat_raw[base + tid + half], p);
    __syncthreads();

    device_ntt_forward_smem(smem, ring_d, fwd_tables + static_cast<size_t>(prime_idx) * ring_d, p.value);

    // Output layout: mat_ntt[prime][col][row][freq]
    const size_t p_stride = static_cast<size_t>(row_width) * n_a * ring_d;
    const size_t dst_base =
        static_cast<size_t>(prime_idx) * p_stride
        + (static_cast<size_t>(col) * n_a + row) * ring_d;
    mat_ntt[dst_base + tid] = smem[tid];
    mat_ntt[dst_base + tid + half] = smem[tid + half];
}

// Fused forward-NTT + L2-cached frequency matvec + inverse-NTT with ZERO intermediate HBM!
// Grid: (live_blocks, NUM_PRIMES), Block: (ring_d / 2), Shared memory: ring_d * 4 B.
// Writes compact residues `y_res[((blk * n_a + row) * NUM_PRIMES + prime) * ring_d + coeff]`.
__global__ void kernel_fused_commit_i16_q64(
    const int16_t* __restrict__ src,
    size_t live_words,
    const uint32_t* __restrict__ mat_ntt, // [NUM_PRIMES][row_width][n_a][ring_d]
    uint32_t* __restrict__ y_res,         // [live_blocks][n_a][NUM_PRIMES][ring_d]
    const Twiddle* __restrict__ fwd_tables,
    const Twiddle* __restrict__ inv_tables,
    const Twiddle* __restrict__ n_inv_table,
    CrtTable crt,
    uint32_t ring_d,
    uint32_t n_a,
    uint32_t pos_per_block,
    uint32_t row_width
) {
    extern __shared__ uint32_t smem[];
    const uint32_t blk = blockIdx.x;
    const uint32_t prime_idx = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t half = ring_d >> 1;

    const PrimeInfo p = crt.primes[prime_idx];
    const uint32_t p_val = p.value;
    const Twiddle* fwd_p = fwd_tables + static_cast<size_t>(prime_idx) * ring_d;
    const Twiddle* inv_p = inv_tables + static_cast<size_t>(prime_idx) * ring_d;
    const Twiddle n_inv_p = n_inv_table[prime_idx];
    const uint32_t* mat_p =
        mat_ntt + static_cast<size_t>(prime_idx) * row_width * n_a * ring_d;

    const size_t blk_ring_base = static_cast<size_t>(blk) * pos_per_block;

    for (uint32_t r0 = 0; r0 < n_a; r0 += 4u) {
        const uint32_t nr = (n_a - r0 < 4u) ? (n_a - r0) : 4u;
        uint64_t acc0[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        uint64_t acc1[4] = {0ULL, 0ULL, 0ULL, 0ULL};

        for (uint32_t col = 0; col < row_width; ++col) {
            const size_t rbase = (blk_ring_base + col) * ring_d;
            const size_t off0 = rbase + tid;
            const size_t off1 = rbase + tid + half;
            smem[tid] = (off0 < live_words) ? signed_i16_mod_p(src[off0], p_val) : 0u;
            smem[tid + half] = (off1 < live_words) ? signed_i16_mod_p(src[off1], p_val) : 0u;
            __syncthreads();

            device_ntt_forward_smem(smem, ring_d, fwd_p, p_val);

            const uint64_t x0 = smem[tid];
            const uint64_t x1 = smem[tid + half];
            const uint32_t* a_col = mat_p + (static_cast<size_t>(col) * n_a + r0) * ring_d;
            if (nr == 4u) {
#pragma unroll
                for (uint32_t r = 0; r < 4u; ++r) {
                    const uint32_t* a_row = a_col + static_cast<size_t>(r) * ring_d;
                    acc0[r] += static_cast<uint64_t>(a_row[tid]) * x0;
                    acc1[r] += static_cast<uint64_t>(a_row[tid + half]) * x1;
                }
            } else {
                for (uint32_t r = 0; r < nr; ++r) {
                    const uint32_t* a_row = a_col + static_cast<size_t>(r) * ring_d;
                    acc0[r] += static_cast<uint64_t>(a_row[tid]) * x0;
                    acc1[r] += static_cast<uint64_t>(a_row[tid + half]) * x1;
                }
            }
            if ((col & 7u) == 7u) {
                for (uint32_t r = 0; r < nr; ++r) {
                    acc0[r] = mod_reduce64(acc0[r], p);
                    acc1[r] = mod_reduce64(acc1[r], p);
                }
            }
            __syncthreads();
        }
        for (uint32_t r = 0; r < nr; ++r) {
            smem[tid] = mod_reduce64(acc0[r], p);
            smem[tid + half] = mod_reduce64(acc1[r], p);
            __syncthreads();
            device_ntt_inverse_smem(smem, ring_d, inv_p, n_inv_p, p_val);
            const size_t dst_base =
                (static_cast<size_t>(blk) * n_a + (r0 + r)) * NUM_PRIMES * ring_d
                + static_cast<size_t>(prime_idx) * ring_d;
            y_res[dst_base + tid] = smem[tid];
            y_res[dst_base + tid + half] = smem[tid + half];
            __syncthreads();
        }
    }
}

// 100%-coalesced 4-prime Garner CRT reconstruction mod (2^64 - 59).
// Grid: (live_blocks * n_a), Block: (ring_d / 2).
__global__ void kernel_crt_reconstruct_q64(
    const uint32_t* __restrict__ y_res, // [live_blocks * n_a][NUM_PRIMES][ring_d]
    uint64_t* __restrict__ out_d,       // [live_blocks * n_a][ring_d]
    CrtTable crt,
    uint32_t ring_d
) {
    const uint32_t br = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t half = ring_d >> 1;
    const uint32_t* base = y_res + static_cast<size_t>(br) * NUM_PRIMES * ring_d;
    uint32_t d0[NUM_PRIMES];
    uint32_t d1[NUM_PRIMES];
#pragma unroll
    for (uint32_t p = 0; p < NUM_PRIMES; ++p) {
        d0[p] = base[static_cast<size_t>(p) * ring_d + tid];
        d1[p] = base[static_cast<size_t>(p) * ring_d + tid + half];
    }
    uint64_t* dst = out_d + static_cast<size_t>(br) * ring_d;
    dst[tid] = q64_crt_reconstruct(d0, crt);
    dst[tid + half] = q64_crt_reconstruct(d1, crt);
}

struct CachedTwiddles {
    uint32_t ring_d{0};
    Twiddle* d_fwd{nullptr};
    Twiddle* d_inv{nullptr};
    Twiddle* d_n_inv{nullptr};
};

struct CachedMatrix {
    uint32_t ring_d{0};
    uint32_t n_a{0};
    uint32_t row_width{0};
    uint64_t a_fingerprint{0};
    uint32_t* d_mat_ntt{nullptr};
};

struct CommitCache {
    bool crt_ready{false};
    CrtTable crt{};
    std::vector<CachedTwiddles> twiddles;
    std::vector<CachedMatrix> matrices;
};

static CommitCache g_commit_cache;

inline uint64_t fingerprint_matrix(const uint64_t* a, size_t len) {
    uint64_t h = 14695981039346656037ULL ^ static_cast<uint64_t>(len);
    size_t step = std::max<size_t>(1, len / 64);
    for (size_t i = 0; i < len; i += step) {
        h ^= a[i];
        h *= 1099511628211ULL;
    }
    if (len > 0) {
        h ^= a[len - 1];
        h *= 1099511628211ULL;
    }
    return h;
}

inline const CachedTwiddles& get_or_build_twiddles(uint32_t ring_d, cudaStream_t s) {
    if (!g_commit_cache.crt_ready) {
        g_commit_cache.crt = make_crt_table();
        g_commit_cache.crt_ready = true;
    }
    for (const auto& t : g_commit_cache.twiddles) {
        if (t.ring_d == ring_d) return t;
    }
    std::vector<Twiddle> h_fwd(NUM_PRIMES * ring_d);
    std::vector<Twiddle> h_inv(NUM_PRIMES * ring_d);
    std::vector<Twiddle> h_n_inv(NUM_PRIMES);
    for (uint32_t p = 0; p < NUM_PRIMES; ++p) {
        build_negacyclic_tables(p, ring_d, h_fwd.data() + p * ring_d, h_inv.data() + p * ring_d, &h_n_inv[p]);
    }
    CachedTwiddles ct{};
    ct.ring_d = ring_d;
    ct.d_fwd = device::alloc<Twiddle>(NUM_PRIMES * ring_d);
    ct.d_inv = device::alloc<Twiddle>(NUM_PRIMES * ring_d);
    ct.d_n_inv = device::alloc<Twiddle>(NUM_PRIMES);
    GPU(cudaMemcpyAsync(ct.d_fwd, h_fwd.data(), h_fwd.size() * sizeof(Twiddle), cudaMemcpyHostToDevice, s));
    GPU(cudaMemcpyAsync(ct.d_inv, h_inv.data(), h_inv.size() * sizeof(Twiddle), cudaMemcpyHostToDevice, s));
    GPU(cudaMemcpyAsync(ct.d_n_inv, h_n_inv.data(), h_n_inv.size() * sizeof(Twiddle), cudaMemcpyHostToDevice, s));
    g_commit_cache.twiddles.push_back(ct);
    return g_commit_cache.twiddles.back();
}

inline const uint32_t* get_or_build_matrix(
    uint32_t ring_d,
    uint32_t n_a,
    uint32_t row_width,
    const uint64_t* a_host,
    const CachedTwiddles& tw,
    Arena& arena,
    cudaStream_t s
) {
    const size_t total_elems = static_cast<size_t>(n_a) * row_width * ring_d;
    const uint64_t fp = fingerprint_matrix(a_host, total_elems);
    for (const auto& m : g_commit_cache.matrices) {
        if (m.ring_d == ring_d && m.n_a == n_a && m.row_width == row_width && m.a_fingerprint == fp) {
            return m.d_mat_ntt;
        }
    }
    if (g_commit_cache.matrices.size() >= 4) {
        GPU(cudaStreamSynchronize(s));
        GPU(cudaFree(g_commit_cache.matrices.front().d_mat_ntt));
        g_commit_cache.matrices.erase(g_commit_cache.matrices.begin());
    }
    const size_t ntt_elems = static_cast<size_t>(NUM_PRIMES) * ring_d * n_a * row_width;
    uint32_t* d_mat_ntt = nullptr;
    GPU(cudaMalloc(&d_mat_ntt, ntt_elems * sizeof(uint32_t)));
    {
        Scope sc(arena);
        uint64_t* d_raw = arena.get<uint64_t>(total_elems);
        GPU(cudaMemcpyAsync(d_raw, a_host, total_elems * sizeof(uint64_t), cudaMemcpyHostToDevice, s));
        dim3 grid(n_a * row_width, NUM_PRIMES);
        kernel_prepare_matrix_q64_coalesced<<<grid, ring_d / 2, static_cast<size_t>(ring_d) * sizeof(uint32_t), s>>>(
            d_raw, d_mat_ntt, tw.d_fwd, g_commit_cache.crt, ring_d, n_a, row_width
        );
        GPU(cudaStreamSynchronize(s));
    }
    g_commit_cache.matrices.push_back({ring_d, n_a, row_width, fp, d_mat_ntt});
    return d_mat_ntt;
}

inline void run_commit_inner_i16(
    const int16_t* d_src,
    size_t live_words,
    uint32_t ring_d,
    uint32_t n_a,
    uint32_t pos_per_block,
    uint32_t row_width,
    uint32_t live_blocks,
    const uint64_t* a_host,
    uint64_t* out_host,
    Arena& arena,
    cudaStream_t s
) {
    if (ring_d < 64u || ring_d > 2048u || (ring_d & (ring_d - 1u)) != 0u) {
        throw std::runtime_error("zk_crt: unsupported ring_d");
    }
    const CachedTwiddles& tw = get_or_build_twiddles(ring_d, s);
    const uint32_t* d_mat_ntt = get_or_build_matrix(ring_d, n_a, row_width, a_host, tw, arena, s);

    Scope sc(arena);
    const size_t y_res_elems = static_cast<size_t>(live_blocks) * n_a * NUM_PRIMES * ring_d;
    const size_t out_elems = static_cast<size_t>(live_blocks) * n_a * ring_d;
    uint32_t* d_y_res = arena.get<uint32_t>(y_res_elems);
    uint64_t* d_out = arena.get<uint64_t>(out_elems);

    dim3 fused_grid(live_blocks, NUM_PRIMES);
    kernel_fused_commit_i16_q64<<<fused_grid, ring_d / 2, static_cast<size_t>(ring_d) * sizeof(uint32_t), s>>>(
        d_src, live_words, d_mat_ntt, d_y_res,
        tw.d_fwd, tw.d_inv, tw.d_n_inv, g_commit_cache.crt,
        ring_d, n_a, pos_per_block, row_width
    );
    kernel_crt_reconstruct_q64<<<live_blocks * n_a, ring_d / 2, 0, s>>>(
        d_y_res, d_out, g_commit_cache.crt, ring_d
    );
    GPU(cudaMemcpyAsync(out_host, d_out, out_elems * sizeof(uint64_t), cudaMemcpyDeviceToHost, s));
    GPU(cudaStreamSynchronize(s));
}

} // namespace zk_crt
} // namespace q4
