#pragma once

// GPU-accelerated 22-variable Stream 2 sumchecks directly on GPU-resident `C_adv`
// (`slot 3`, 2^22 signed `int16_t`s = 8 MiB):
//   1. Global 22-var degree-3 Booleanity: sum_x w_bool(x) * C_adv(x) * (C_adv(x) - 1) == 0
//   2. 22-var degree-2 AdvBatchOpener collapse: sum_x w_open(x) * C_adv(x) == goal
//
// Uses transient scratch inside `g_ctx.arena` (zero permanent VRAM) and matches
// `src/zk/adv_table.rs` bit-for-bit.

#include "core.cuh"

namespace q4 {
namespace zk_s2 {

constexpr int ADV_N = 1 << 22;

struct S2State {
    bool active{false};
    size_t saved_arena_pos{0};
    E* w_cur{nullptr};
    E* a_cur{nullptr};
    E* w_alt{nullptr};
    E* a_alt{nullptr};
    E* d_part{nullptr};
    E* d_out{nullptr};
};

static S2State g_s2;

G void kernel_adv_bool_init(
    const S* __restrict__ adv_src,
    const E* __restrict__ rw0,
    const E* __restrict__ scw0,
    const E* __restrict__ rw1,
    const E* __restrict__ scw1,
    const E* __restrict__ rw2,
    const E* __restrict__ scw2,
    const E* __restrict__ rw3a,
    const E* __restrict__ scw3a,
    const E* __restrict__ rw3b,
    const E* __restrict__ scw3b,
    E* __restrict__ w_out,
    E* __restrict__ a_out
) {
    for (int x = gid(); x < ADV_N; x += stride()) {
        int v = int(adv_src[x]);
        a_out[x] = v ? num(I(v)) : E{};

        E w{};
        if (x < (1 << 20)) {
            E sc = scw0[x >> 10];
            if (!zero(sc)) w = sc * rw0[x & 1023];
        } else if (x < (2 << 20)) {
            int u = x - (1 << 20);
            E sc = scw1[u >> 12];
            if (!zero(sc)) w = sc * rw1[u & 4095];
        } else if (x < (3 << 20)) {
            int u = x - (2 << 20);
            E sc = scw2[u >> 12];
            if (!zero(sc)) w = sc * rw2[u & 4095];
        } else if (x < (3 << 20) + (1 << 19)) {
            int u = x - (3 << 20);
            E sc = scw3a[u >> 8];
            if (!zero(sc)) w = sc * rw3a[u & 255];
        } else if (x < (3 << 20) + (1 << 19) + (1 << 18)) {
            int u = x - ((3 << 20) + (1 << 19));
            E sc = scw3b[u >> 7];
            if (!zero(sc)) w = sc * rw3b[u & 127];
        }
        w_out[x] = w;
    }
}

G void kernel_adv_open_base(
    const S* __restrict__ adv_src,
    int n_full,
    const E* __restrict__ full_lo,
    const E* __restrict__ full_shi,
    E* __restrict__ w_out,
    E* __restrict__ a_out
) {
    for (int x = gid(); x < ADV_N; x += stride()) {
        int v = int(adv_src[x]);
        a_out[x] = v ? num(I(v)) : E{};

        E acc{};
        int lo = x & 2047;
        int hi = x >> 11;
        for (int f = 0; f < n_full; ++f) {
            addto(acc, full_shi[f * 2048 + hi] * full_lo[f * 2048 + lo]);
        }
        w_out[x] = acc;
    }
}

G void kernel_adv_open_stripes(
    int n_groups,
    const U32* __restrict__ grp_off,
    const U32* __restrict__ grp_len,
    const U32* __restrict__ grp_beg,
    const U32* __restrict__ grp_end,
    const U32* __restrict__ stripe_rw_off,
    const E* __restrict__ stripe_scale,
    const E* __restrict__ rw_pool,
    E* __restrict__ w_out
) {
    int g = blockIdx.x;
    if (g >= n_groups) return;
    U32 off = grp_off[g];
    U32 len = grp_len[g];
    U32 beg = grp_beg[g];
    U32 end = grp_end[g];
    for (U32 r = threadIdx.x; r < len; r += blockDim.x) {
        E acc = w_out[off + r];
        for (U32 k = beg; k < end; ++k) {
            addto(acc, stripe_scale[k] * rw_pool[stripe_rw_off[k] + r]);
        }
        w_out[off + r] = acc;
    }
}

// Degree-3 round evaluation for w * a * (a - 1): returns [g(0), g(2), g(3)].
G void kernel_sc_deg3_round(
    const E* __restrict__ w,
    const E* __restrict__ a,
    int half,
    E* __restrict__ part
) {
    E acc[3]{};
    for (int i = gid(); i < half; i += stride()) {
        E w0 = w[2 * i], w1 = w[2 * i + 1];
        E a0 = a[2 * i], a1 = a[2 * i + 1];
        if (!zero(a0)) addto(acc[0], w0 * a0 * (a0 - ONE));
        E dw = w1 - w0;
        E da = a1 - a0;
        E w2 = w1 + dw;
        E a2 = a1 + da;
        if (!zero(a2)) addto(acc[1], w2 * a2 * (a2 - ONE));
        E w3 = w2 + dw;
        E a3 = a2 + da;
        if (!zero(a3)) addto(acc[2], w3 * a3 * (a3 - ONE));
    }
    sums<3>(acc, part + 3 * blockIdx.x);
}

// Degree-2 round evaluation for w * a: returns [g(0), g(2)].
G void kernel_sc_deg2_round(
    const E* __restrict__ w,
    const E* __restrict__ a,
    int half,
    E* __restrict__ part
) {
    E acc[2]{};
    for (int i = gid(); i < half; i += stride()) {
        E w0 = w[2 * i], w1 = w[2 * i + 1];
        E a0 = a[2 * i], a1 = a[2 * i + 1];
        addto(acc[0], w0 * a0);
        E w2 = (w1 + w1) - w0;
        E a2 = (a1 + a1) - a0;
        addto(acc[1], w2 * a2);
    }
    sums<2>(acc, part + 2 * blockIdx.x);
}

G void kernel_sc_fold(
    const E* __restrict__ w_in,
    const E* __restrict__ a_in,
    E* __restrict__ w_out,
    E* __restrict__ a_out,
    int half,
    E r
) {
    for (int i = gid(); i < half; i += stride()) {
        E w0 = w_in[2 * i], w1 = w_in[2 * i + 1];
        E a0 = a_in[2 * i], a1 = a_in[2 * i + 1];
        w_out[i] = w0 + (w1 - w0) * r;
        a_out[i] = a0 + (a1 - a0) * r;
    }
}

inline void reset(Arena& arena) {
    if (g_s2.active) {
        arena.pos = g_s2.saved_arena_pos;
        g_s2 = {};
    }
}

inline void alloc_buffers(Arena& arena) {
    reset(arena);
    g_s2.saved_arena_pos = arena.pos;
    g_s2.w_cur = arena.get<E>(ADV_N);
    g_s2.a_cur = arena.get<E>(ADV_N);
    g_s2.w_alt = arena.get<E>(ADV_N / 2);
    g_s2.a_alt = arena.get<E>(ADV_N / 2);
    g_s2.d_part = arena.get<E>(1024 * 3);
    g_s2.d_out = arena.get<E>(3);
    g_s2.active = true;
}

inline void init_bool(
    const S* adv_src,
    const uint64_t* packed_tables_u64, // rw0(1024), scw0(1024), rw1(4096), scw1(256), rw2(4096), scw2(256), rw3a(256), scw3a(2048), rw3b(128), scw3b(2048)
    Arena& arena,
    cudaStream_t s
) {
    alloc_buffers(arena);
    constexpr size_t TOTAL_TBL = 1024 + 1024 + 4096 + 256 + 4096 + 256 + 256 + 2048 + 128 + 2048;
    Scope sc(arena);
    E* d_tbl = arena.get<E>(TOTAL_TBL);
    GPU(cudaMemcpyAsync(d_tbl, packed_tables_u64, TOTAL_TBL * sizeof(E), cudaMemcpyHostToDevice, s));
    const E* rw0 = d_tbl;
    const E* scw0 = rw0 + 1024;
    const E* rw1 = scw0 + 1024;
    const E* scw1 = rw1 + 4096;
    const E* rw2 = scw1 + 256;
    const E* scw2 = rw2 + 4096;
    const E* rw3a = scw2 + 256;
    const E* scw3a = rw3a + 256;
    const E* rw3b = scw3a + 2048;
    const E* scw3b = rw3b + 128;
    kernel_adv_bool_init<<<blocks(ADV_N), 256, 0, s>>>(
        adv_src, rw0, scw0, rw1, scw1, rw2, scw2, rw3a, scw3a, rw3b, scw3b,
        g_s2.w_cur, g_s2.a_cur
    );
    GPU(cudaStreamSynchronize(s));
}

inline void init_open(
    const S* adv_src,
    int n_full,
    const uint64_t* full_lo_u64,
    const uint64_t* full_shi_u64,
    int n_groups,
    const uint32_t* grp_off,
    const uint32_t* grp_len,
    const uint32_t* grp_beg,
    const uint32_t* grp_end,
    int n_stripes,
    const uint32_t* stripe_rw_off,
    const uint64_t* stripe_scale_u64,
    int rw_pool_len,
    const uint64_t* rw_pool_u64,
    Arena& arena,
    cudaStream_t s
) {
    alloc_buffers(arena);
    Scope sc(arena);
    E* d_flo = n_full > 0 ? arena.get<E>(size_t(n_full) * 2048) : nullptr;
    E* d_fshi = n_full > 0 ? arena.get<E>(size_t(n_full) * 2048) : nullptr;
    if (n_full > 0) {
        GPU(cudaMemcpyAsync(d_flo, full_lo_u64, size_t(n_full) * 2048 * sizeof(E), cudaMemcpyHostToDevice, s));
        GPU(cudaMemcpyAsync(d_fshi, full_shi_u64, size_t(n_full) * 2048 * sizeof(E), cudaMemcpyHostToDevice, s));
    }
    kernel_adv_open_base<<<blocks(ADV_N), 256, 0, s>>>(
        adv_src, n_full, d_flo, d_fshi, g_s2.w_cur, g_s2.a_cur
    );
    if (n_groups > 0 && n_stripes > 0) {
        U32* d_go = arena.get<U32>(n_groups);
        U32* d_gl = arena.get<U32>(n_groups);
        U32* d_gb = arena.get<U32>(n_groups);
        U32* d_ge = arena.get<U32>(n_groups);
        U32* d_srw = arena.get<U32>(n_stripes);
        E* d_ss = arena.get<E>(n_stripes);
        E* d_rwp = arena.get<E>(std::max(1, rw_pool_len));
        GPU(cudaMemcpyAsync(d_go, grp_off, size_t(n_groups) * 4, cudaMemcpyHostToDevice, s));
        GPU(cudaMemcpyAsync(d_gl, grp_len, size_t(n_groups) * 4, cudaMemcpyHostToDevice, s));
        GPU(cudaMemcpyAsync(d_gb, grp_beg, size_t(n_groups) * 4, cudaMemcpyHostToDevice, s));
        GPU(cudaMemcpyAsync(d_ge, grp_end, size_t(n_groups) * 4, cudaMemcpyHostToDevice, s));
        GPU(cudaMemcpyAsync(d_srw, stripe_rw_off, size_t(n_stripes) * 4, cudaMemcpyHostToDevice, s));
        GPU(cudaMemcpyAsync(d_ss, stripe_scale_u64, size_t(n_stripes) * sizeof(E), cudaMemcpyHostToDevice, s));
        if (rw_pool_len > 0) {
            GPU(cudaMemcpyAsync(d_rwp, rw_pool_u64, size_t(rw_pool_len) * sizeof(E), cudaMemcpyHostToDevice, s));
        }
        kernel_adv_open_stripes<<<n_groups, 256, 0, s>>>(
            n_groups, d_go, d_gl, d_gb, d_ge, d_srw, d_ss, d_rwp, g_s2.w_cur
        );
    }
    GPU(cudaStreamSynchronize(s));
}

inline void round_deg3(int half, uint64_t* out3_u64, cudaStream_t s) {
    need(g_s2.active, "zk_s2 not active");
    int grid = std::min(1024, (half + 255) / 256);
    kernel_sc_deg3_round<<<grid, 256, 0, s>>>(g_s2.w_cur, g_s2.a_cur, half, g_s2.d_part);
    sum_columns<3><<<1, 256, 0, s>>>(g_s2.d_out, g_s2.d_part, grid);
    GPU(cudaMemcpyAsync(out3_u64, g_s2.d_out, 3 * sizeof(E), cudaMemcpyDeviceToHost, s));
    GPU(cudaStreamSynchronize(s));
}

inline void round_deg2(int half, uint64_t* out2_u64, cudaStream_t s) {
    need(g_s2.active, "zk_s2 not active");
    int grid = std::min(1024, (half + 255) / 256);
    kernel_sc_deg2_round<<<grid, 256, 0, s>>>(g_s2.w_cur, g_s2.a_cur, half, g_s2.d_part);
    sum_columns<2><<<1, 256, 0, s>>>(g_s2.d_out, g_s2.d_part, grid);
    GPU(cudaMemcpyAsync(out2_u64, g_s2.d_out, 2 * sizeof(E), cudaMemcpyDeviceToHost, s));
    GPU(cudaStreamSynchronize(s));
}

inline void fold(int half, const uint64_t* r_u64, cudaStream_t s) {
    need(g_s2.active, "zk_s2 not active");
    E r{r_u64[0], r_u64[1]};
    kernel_sc_fold<<<blocks(half), 256, 0, s>>>(
        g_s2.w_cur, g_s2.a_cur, g_s2.w_alt, g_s2.a_alt, half, r
    );
    std::swap(g_s2.w_cur, g_s2.w_alt);
    std::swap(g_s2.a_cur, g_s2.a_alt);
}

inline void download_tail_and_end(
    int cur_len,
    uint64_t* out_w_u64,
    uint64_t* out_a_u64,
    Arena& arena,
    cudaStream_t s
) {
    need(g_s2.active, "zk_s2 not active");
    GPU(cudaMemcpyAsync(out_w_u64, g_s2.w_cur, size_t(cur_len) * sizeof(E), cudaMemcpyDeviceToHost, s));
    GPU(cudaMemcpyAsync(out_a_u64, g_s2.a_cur, size_t(cur_len) * sizeof(E), cudaMemcpyDeviceToHost, s));
    GPU(cudaStreamSynchronize(s));
    reset(arena);
}

} // namespace zk_s2
} // namespace q4
