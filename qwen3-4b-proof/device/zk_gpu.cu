// GPU driver and C FFI bridge for Whiteout statistical-ZK Qwen3-4B-Instruct-2507.
//
// Builds in two modes:
//   1. Standalone binary (`zk_gen`): exact integer Qwen3-4B autoregressive generator and
//      36-layer forward-trace + zero-leak witness extractor on 1x RTX 5090 (32 GiB VRAM).
//   2. Shared library (`-DQ4_ZK_SHARED -shared -Xcompiler -fPIC` -> `libqwen3_zk_gpu.so`):
//      exports GPU-resident `pack`, `fold_csr`, `eval_mle`, `project_emb`, `infer_extract`,
//      and `download_group`/`upload_group` consumed dynamically by Rust `zk_author` via
//      `crate::zk::gpu_source::GpuZkRuntime` (with bit-for-bit `Q4_ZK_GPU_AUDIT=1` mode).

#include "generate.cuh"
#include "source.cuh"
#include "trace.cuh"
#include "zk_crt_commit.cuh"
#include "zk_stream2.cuh"

namespace q4 {

// High-occupancy warp-collaborative signed subring coefficient packing kernel matching
// `akita_cpu_backend::SubringCoefficientPackingBatchKernel` bit-for-bit.
//
// For a 1-polynomial signed `i16` group of `blocks_count * pos * d` entries:
//   stride_v = weights_len / pos, width = d / stride_v.
//   out[blk * width + j] = sum_{p=0..pos-1} sum_{k=0..stride_v-1}
//       src[((blk * pos + p) * d) + (j * stride_v + k)] * weights[p * stride_v + k]
// Uses `InLimbs` (zero Solinas reductions per element; flushes every 16,384 terms to
// guarantee zero int64 overflow for arbitrary `pos * stride_v`).
G void zk_pack_warp_kernel(
    const S* __restrict__ src,
    size_t live_words,
    int d,
    int pos,
    int blocks_count,
    int stride_v,
    int width,
    const E* __restrict__ weights,
    E* __restrict__ out
) {
    int total_warps = blocks_count * width;
    int total_terms = pos * stride_v;
    int l = lane();
    for (int wid = gid() >> 5; wid < total_warps; wid += stride() >> 5) {
        int blk = wid / width;
        int j = wid % width;
        size_t base_blk = size_t(blk) * size_t(pos) * size_t(d) + size_t(j) * size_t(stride_v);
        InLimbs acc{};
        E total{};
        int flushed = 0;
        for (int idx = l; idx < total_terms; idx += 32) {
            int p = idx / stride_v;
            int k = idx % stride_v;
            size_t off = base_blk + size_t(p) * size_t(d) + size_t(k);
            if (off < live_words) {
                int v = int(src[off]);
                if (v) acc.put(weights[idx], v);
            }
            flushed++;
            if ((flushed & 16383) == 0) {
                addto(total, acc.get());
                acc = {};
            }
        }
        addto(total, acc.get());
        total = warp(total);
        if (!l) out[wid] = total;
    }
}

// Shared-memory double-buffered branchless CSR sparse negacyclic Fold-0 kernel for
// power-of-2 ring dims `256 <= d <= 2048` (e.g. `d = 1024` for Qwen3-4B).
//
// Stores `[-src[0..d], +src[0..d]]` as `int32_t` in shared memory (8 KiB for `d = 1024`),
// turning every negacyclic rotation `r >= j ? +c*src[r-j] : -c*src[r+d-j]` into a single
// branchless `int32_t` `IMAD`: `blk_acc[q] += c * s_poly[d + r - j]`.
G void zk_fold_csr_smem_kernel(
    const S* __restrict__ src,
    size_t live_words,
    int d,
    int pos,
    int blocks_count,
    const U32* __restrict__ row_starts,
    const U32* __restrict__ positions,
    const int8_t* __restrict__ coeffs,
    int32_t* __restrict__ out,
    unsigned* __restrict__ overflow_flag
) {
    extern __shared__ int32_t s_poly[];
    int p = blockIdx.x;
    if (p >= pos) return;
    int tid = threadIdx.x; // 0..255
    int reps = d >> 8;     // d / 256 (1..8)
    I acc[8]{};
    for (int blk = 0; blk < blocks_count; blk++) {
        U32 beg = row_starts[blk];
        U32 end = row_starts[blk + 1];
        if (beg == end) continue;
        size_t base = (size_t(blk) * size_t(pos) + size_t(p)) * size_t(d);
        for (int q = 0; q < reps; q++) {
            int idx = tid + (q << 8);
            size_t off = base + size_t(idx);
            int32_t v = (off < live_words) ? int32_t(src[off]) : 0;
            s_poly[idx] = -v;
            s_poly[d + idx] = v;
        }
        __syncthreads();
        int32_t blk_acc[8]{};
        for (U32 t = beg; t < end; t++) {
            int off_j = d - int(positions[t]);
            int32_t c = int32_t(coeffs[t]);
            #pragma unroll
            for (int q = 0; q < 8; q++) {
                if (q >= reps) break;
                int r = tid + (q << 8);
                blk_acc[q] += c * s_poly[off_j + r];
            }
        }
        #pragma unroll
        for (int q = 0; q < 8; q++) {
            if (q >= reps) break;
            acc[q] += I(blk_acc[q]);
        }
        __syncthreads();
    }
    for (int q = 0; q < reps; q++) {
        int r = tid + (q << 8);
        if (acc[q] < INT32_MIN || acc[q] > INT32_MAX) {
            atomicExch(overflow_flag, 1u);
        }
        out[size_t(p) * size_t(d) + size_t(r)] = int32_t(acc[q]);
    }
}

// Fallback CSR sparse negacyclic Fold-0 kernel for small `d < 256` or `d > 2048`.
G void zk_fold_csr_kernel(
    const S* __restrict__ src,
    size_t live_words,
    int d,
    int pos,
    int blocks_count,
    const U32* __restrict__ row_starts,
    const U32* __restrict__ positions,
    const int8_t* __restrict__ coeffs,
    int32_t* __restrict__ out,
    unsigned* __restrict__ overflow_flag
) {
    int total = pos * d;
    for (int idx = gid(); idx < total; idx += stride()) {
        int p = idx / d;
        int r = idx % d;
        I acc = 0;
        for (int blk = 0; blk < blocks_count; blk++) {
            U32 beg = row_starts[blk];
            U32 end = row_starts[blk + 1];
            if (beg == end) continue;
            size_t base = (size_t(blk) * size_t(pos) + size_t(p)) * size_t(d);
            for (U32 t = beg; t < end; t++) {
                int j = int(positions[t]);
                int c = int(coeffs[t]);
                int src_idx = r >= j ? (r - j) : (r + d - j);
                int eff_c = r >= j ? c : -c;
                size_t off = base + size_t(src_idx);
                if (off < live_words) {
                    acc += I(eff_c) * I(src[off]);
                }
            }
        }
        if (acc < INT32_MIN || acc > INT32_MAX) {
            atomicExch(overflow_flag, 1u);
        }
        out[idx] = int32_t(acc);
    }
}

// High-throughput factorized GPU multilinear evaluation of signed `i16` array `src[0..2^n]`
// using `InLimbs` accumulation (zero per-element Solinas reductions!).
G void zk_eval_mle_kernel(
    const S* __restrict__ src,
    size_t live_words,
    const E* __restrict__ eq_lo,
    int n_lo_len,
    const E* __restrict__ eq_hi,
    int n_hi_len,
    E* __restrict__ partials
) {
    for (int hi = blockIdx.x; hi < n_hi_len; hi += gridDim.x) {
        size_t base = size_t(hi) * size_t(n_lo_len);
        InLimbs acc{};
        E sum{};
        int cnt = 0;
        for (int lo = threadIdx.x; lo < n_lo_len; lo += blockDim.x) {
            size_t off = base + size_t(lo);
            if (off < live_words) {
                int v = int(src[off]);
                if (v) acc.put(eq_lo[lo], v);
            }
            cnt++;
            if ((cnt & 16383) == 0) {
                addto(sum, acc.get());
                acc = {};
            }
        }
        addto(sum, acc.get());
        sum = all(sum);
        if (!threadIdx.x) addto(partials[blockIdx.x], sum * eq_hi[hi]);
    }
}

// Exact projected `W_emb[j] = <W_emb[j], proj_vec[0..H]>` for `j in 0..V` (zero-padded to `2^18`).
// Note: tile layout of `W_emb` is `(row / K) * 5` tiles of `K x K`, row offset `row % K`.
G void zk_project_emb_kernel(Model m, const E* __restrict__ proj_vec, E* __restrict__ out_emb) {
    int row = gid() >> 5;
    if (row >= (1 << 18)) return;
    if (row >= V) {
        if (!lane()) out_emb[row] = E{};
        return;
    }
    E v = project(m, (row / K) * 5, row % K, proj_vec);
    if (!lane()) out_emb[row] = v;
}

// Extract CNT bit-plane from signed trace `word_lo` (first `n_bits` bits).
G void zk_extract_cnt_bits(Trace x, int n_bits, B* __restrict__ out_bits) {
    for (int i = gid(); i < n_bits; i += stride()) {
        int plane = CNT + (i / M);
        int off = i % M;
        int w = x.ordinary(plane, off);
        out_bits[i] = B(w & 1);
    }
}

struct ZkIopState {
    bool prepared{false};
    bool phase1_done{false};
    size_t saved_arena_pos{0};
    Shape shape{};
    B* head{};
    E* fields{};
    E* masked{};
    E* pads{};
    E* coins{};
    Keys keys{};
    Forms f{};
    Rows rows{};
    E* hist{};
    E* sums_out{};
    Program* prog{};
    int cm_slot_begin{-1};
    int pow22_slot{-1};
};

struct ZkGpuContext {
    cudaStream_t s{};
    Model model{};
    S* model_owned{};
    Constants* constants_owned{};
    S* labels_owned{};
    U* pin_owned{};
    Arena* arena{};
    Blas* blas{};
    S* trace_src{};
    S* late_src{};
    S* adv_src{};
    Trace trace{};
    U32* ids{};
    Mail* mail{};
    int hist_mode{1};
    bool initialized{false};
    ZkIopState iop{};
};

static ZkGpuContext g_ctx;

// Lightweight model loader that does NOT require `32.layout`/`32.setup` or clear Akita Stack
// (saves ~2 GiB VRAM and ~1.5s startup on RTX 5090 while verifying the exact SHA-256 `PIN`).
inline void init_context(const char* weights_path, const char* reg_path) {
    if (g_ctx.initialized) return;
    auto t0 = Clock::now();
    GPU(cudaStreamCreateWithFlags(&g_ctx.s, cudaStreamNonBlocking));

    std::ifstream f(reg_path, std::ios::binary), w(weights_path, std::ios::binary);
    auto r = device::read<B>(f, 48 + sizeof(Constants) + 256);
    need(f.peek() == EOF && sha(r.data(), r.size()) == PIN, "registration PIN mismatch");
    Constants* c = device::alloc<Constants>(1);
    GPU(cudaMemcpy(c, r.data() + 48, sizeof(*c), cudaMemcpyHostToDevice));
    U* pin = device::alloc<U>(4);
    B digest[32];
    SHA256(r.data(), r.size(), digest);
    GPU(cudaMemcpy(pin, digest, 32, cudaMemcpyHostToDevice));
    S* labels = device::alloc<S>((32 << 18) + 1);
    S* source = device::alloc<S>(1ull << 32);
    {
        std::vector<S> buf(1 << 24);
        for (unsigned i = 0; i < 256; i++) {
            need(bool(w.read(reinterpret_cast<char*>(buf.data()), 1 << 25)), "signed weights read");
            GPU(cudaMemcpy(source + (size_t(i) << 24), buf.data(), 1 << 25, cudaMemcpyHostToDevice));
        }
        need(w.peek() == EOF, "weights trailing bytes");
    }
    activate_table<<<32768, 256, 0, g_ctx.s>>>(c, labels);
    g_ctx.model_owned = source;
    g_ctx.constants_owned = c;
    g_ctx.labels_owned = labels;
    g_ctx.pin_owned = pin;
    g_ctx.model = {source, c, labels, pin};

    g_ctx.trace_src = device::alloc<S>(NSIGNED);
    g_ctx.late_src = device::alloc<S>(8 * CELLS);
    g_ctx.adv_src = device::alloc<S>(1 << 22);
    GPU(cudaMemsetAsync(g_ctx.trace_src, 0, size_t(NSIGNED) * sizeof(S), g_ctx.s));
    GPU(cudaMemsetAsync(g_ctx.late_src, 0, size_t(8 * CELLS) * sizeof(S), g_ctx.s));
    GPU(cudaMemsetAsync(g_ctx.adv_src, 0, (size_t(1) << 22) * sizeof(S), g_ctx.s));

    int max_smem = 0;
    GPU(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    g_ctx.hist_mode = std::getenv("Q4_GLOBAL") != nullptr ? 0
                    : max_smem >= 131072 ? 2
                    : max_smem >= 65536  ? 1
                                         : 0;
    if (g_ctx.hist_mode == 2)
        GPU(cudaFuncSetAttribute(count_words, cudaFuncAttributeMaxDynamicSharedMemorySize, 131072));
    else if (g_ctx.hist_mode == 1)
        GPU(cudaFuncSetAttribute(count_words_64k, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));

    size_t free_mem = 0, total_mem = 0;
    GPU(cudaMemGetInfo(&free_mem, &total_mem));
    size_t arena_gib = (free_mem >= (size_t(18) << 30)) ? 16
                     : (free_mem >= (size_t(16) << 30)) ? 14
                                                        : 10;
    if (const char* env = std::getenv("Q4_ARENA_GIB")) arena_gib = std::stoull(env);
    g_ctx.arena = new Arena(arena_gib << 30);
    g_ctx.ids = g_ctx.arena->get<U32>(T + 8);
    g_ctx.mail = g_ctx.arena->get<Mail>(1);
    g_ctx.trace = allocate(*g_ctx.arena, reinterpret_cast<W*>(g_ctx.trace_src));
    g_ctx.blas = new Blas(g_ctx.s, g_ctx.arena->get<B>(32 << 20));
    GPU(cudaStreamSynchronize(g_ctx.s));
    g_ctx.initialized = true;
    fprintf(stderr, "zk_gpu_init_ok ms=%.1f vram_gib=%.2f hist_mode=%d\n",
            elapsed(t0), double(device::device_used()) / double(1ull << 30), g_ctx.hist_mode);
}

inline int run_generate(
    const U32* prompt_ids,
    int prompt_len,
    int max_new,
    U32* out_ids,
    int* out_total_len
) {
    need(g_ctx.initialized, "zk_gpu not initialized");
    need(prompt_len > 0 && prompt_len + max_new <= T, "invalid generation length");
    Scope sc(*g_ctx.arena);
    auto a = g_ctx.arena->get<Step>(1);
    GPU(cudaMemsetAsync(a, 0, sizeof(Step), g_ctx.s));
    U32 p_u32 = U32(prompt_len);
    GPU(cudaMemcpyAsync(&a->prompt, &p_u32, 4, cudaMemcpyHostToDevice, g_ctx.s));
    GPU(cudaMemcpyAsync(a->ids, prompt_ids, size_t(prompt_len) * 4, cudaMemcpyHostToDevice, g_ctx.s));
    GPU(cudaStreamSynchronize(g_ctx.s));

    device::Capture gen_step;
    gen_step.build(g_ctx.s, [&] { step(g_ctx.s, g_ctx.model, a); });

    int generated = 0;
    for (int j = 0; j < prompt_len + max_new - 1; j++) {
        gen_step.run(g_ctx.s);
        if (j >= prompt_len - 1) {
            GPU(cudaStreamSynchronize(g_ctx.s));
            U32 tok = 0;
            GPU(cudaMemcpy(&tok, &a->ids[j + 1], 4, cudaMemcpyDeviceToHost));
            generated++;
            if (tok == 151643 || tok == 151645) break;
        }
    }
    GPU(cudaStreamSynchronize(g_ctx.s));
    auto stat = device::download(&a->mail, 1)[0];
    if (stat.err) {
        fprintf(stderr, "zk_gpu generate err=%u\n", stat.err);
        return int(stat.err);
    }
    int total = prompt_len + generated;
    GPU(cudaMemcpy(out_ids, a->ids, size_t(total) * 4, cudaMemcpyDeviceToHost));
    *out_total_len = total;
    return 0;
}

// Run full 36-layer integer inference + CNT bit-plane histogram materialization on GPU.
inline int run_infer_and_populate_cnt(
    const U32* req_words,
    int live,
    int resp,
    int keep,
    double* out_forward_ms
) {
    need(g_ctx.initialized, "zk_gpu not initialized");
    Scope sc(*g_ctx.arena);
    GPU(cudaMemcpyAsync(g_ctx.ids, req_words, (T + 8) * 4, cudaMemcpyHostToDevice, g_ctx.s));
    GPU(cudaMemsetAsync(g_ctx.mail, 0, sizeof(Mail), g_ctx.s));
    Program p{
        Shape{live, resp, keep},
        g_ctx.model,
        g_ctx.trace,
        g_ctx.s,
        *g_ctx.arena,
        g_ctx.ids,
        g_ctx.mail,
        nullptr,
        nullptr,
        nullptr,
    };
    p.low_vram = true;
    auto t0 = Clock::now();
    infer(p, *g_ctx.blas);

    // Populate exterior, row_witness, and CNT bit-planes directly into `trace_src`!
    Keys keys{p.a.get<int>(NEG + POS)};
    exterior(p, keys);
    row_witness<<<blocks(ROWS), 256, 0, g_ctx.s>>>(p.x, p.mail);
    {
        Scope hsc(*g_ctx.arena);
        auto h = p.a.get<unsigned>(256 * BASE + 16 * RAD);
        GPU(cudaMemsetAsync(h, 0, 4 * (256 * BASE + 16 * RAD), g_ctx.s));
        if (g_ctx.hist_mode == 2)
            count_words<<<256, 1024, 131072, g_ctx.s>>>(p.x.word_lo, p.x.word_hi, WIDE * M, h);
        else if (g_ctx.hist_mode == 1)
            count_words_64k<<<256, 1024, 65536, g_ctx.s>>>(p.x.word_lo, p.x.word_hi, WIDE * M, h);
        else
            histogram<16, 256><<<32768, 256, 0, g_ctx.s>>>(p.x, h, p.mail);
        histogram<20, 16><<<32768, 256, 0, g_ctx.s>>>(p.x, h + 256 * BASE, p.mail);
        count_bits<16, 256><<<blocks(BASE), 256, 0, g_ctx.s>>>(h, g_ctx.trace_src + CNT * M);
        count_bits<20, 16><<<blocks(RAD), 256, 0, g_ctx.s>>>(h + 256 * BASE, g_ctx.trace_src + CNT * M + NDIG);
    }

    GPU(cudaStreamSynchronize(g_ctx.s));
    *out_forward_ms = elapsed(t0);
    auto stat = device::download(g_ctx.mail, 1)[0];
    if (stat.err) {
        fprintf(stderr, "zk_gpu infer err=%u\n", stat.err);
        return int(stat.err);
    }
    return 0;
}

inline S* group_ptr(int group_idx, size_t& live) {
    if (group_idx == 0) {
        live = size_t(8) * size_t(CELLS); // 2^26
        return g_ctx.late_src;
    } else if (group_idx == 1) {
        live = size_t(NSIGNED); // 2^30
        return g_ctx.trace_src;
    } else if (group_idx == 2) {
        live = size_t(1) << 32; // 2^32
        return g_ctx.model_owned;
    } else {
        live = size_t(1) << 22; // 2^22
        return g_ctx.adv_src;
    }
}

inline void reset_iop_state() {
    if (g_ctx.iop.prog) {
        delete g_ctx.iop.prog;
        g_ctx.iop.prog = nullptr;
    }
    if (g_ctx.iop.prepared) {
        g_ctx.arena->pos = g_ctx.iop.saved_arena_pos;
    }
    g_ctx.iop = {};
}

// Phase 0: run 36-layer integer inference, populate `trace_src` (2^30 signed i16s), and build
// prover-local `Q4Head38` `Advice` bytes so Rust can commit `C_adv` and `C_trace` and derive
// Whiteout's `zk_init_seed` before starting the masked 36-layer IOP.
inline int run_iop_prepare(
    const U32* req_words,
    int live,
    int resp,
    int keep,
    B* out_head_buf,
    int max_head_len,
    int* out_head_len,
    double* out_forward_ms
) {
    need(g_ctx.initialized, "zk_gpu not initialized");
    reset_iop_state();
    g_ctx.iop.saved_arena_pos = g_ctx.arena->pos;
    g_ctx.iop.prepared = true;
    g_ctx.iop.shape = Shape{live, resp, keep};

    g_ctx.iop.head = g_ctx.arena->get<B>(MAX_PUBLIC);
    g_ctx.iop.fields = g_ctx.arena->get<E>(MAX_FIELDS);
    g_ctx.iop.masked = g_ctx.arena->get<E>(MAX_FIELDS);
    g_ctx.iop.pads = g_ctx.arena->get<E>(7716);
    g_ctx.iop.coins = g_ctx.arena->get<E>(12 * 1024 * 1024);
    g_ctx.iop.keys = Keys{g_ctx.arena->get<int>(NEG + POS)};

    GPU(cudaMemcpyAsync(g_ctx.ids, req_words, (T + 8) * 4, cudaMemcpyHostToDevice, g_ctx.s));
    GPU(cudaMemsetAsync(g_ctx.mail, 0, sizeof(Mail), g_ctx.s));

    Program p{
        g_ctx.iop.shape,
        g_ctx.model,
        g_ctx.trace,
        g_ctx.s,
        *g_ctx.arena,
        g_ctx.ids,
        g_ctx.mail,
        g_ctx.iop.head,
        g_ctx.iop.fields,
        g_ctx.iop.coins,
    };
    p.low_vram = true;

    auto t0 = Clock::now();
    infer(p, *g_ctx.blas);
    exterior(p, g_ctx.iop.keys);
    row_witness<<<blocks(ROWS), 256, 0, g_ctx.s>>>(p.x, p.mail);
    {
        Scope tmp(*g_ctx.arena);
        auto h = p.a.get<unsigned>(256 * BASE + 16 * RAD);
        GPU(cudaMemsetAsync(h, 0, 4 * (256 * BASE + 16 * RAD), g_ctx.s));
        if (g_ctx.hist_mode == 2)
            count_words<<<256, 1024, 131072, g_ctx.s>>>(p.x.word_lo, p.x.word_hi, WIDE * M, h);
        else if (g_ctx.hist_mode == 1)
            count_words_64k<<<256, 1024, 65536, g_ctx.s>>>(p.x.word_lo, p.x.word_hi, WIDE * M, h);
        else
            histogram<16, 256><<<32768, 256, 0, g_ctx.s>>>(p.x, h, p.mail);
        histogram<20, 16><<<32768, 256, 0, g_ctx.s>>>(p.x, h + 256 * BASE, p.mail);
        count_bits<16, 256><<<blocks(BASE), 256, 0, g_ctx.s>>>(h, g_ctx.trace_src + CNT * M);
        count_bits<20, 16><<<blocks(RAD), 256, 0, g_ctx.s>>>(h + 256 * BASE, g_ctx.trace_src + CNT * M + NDIG);
        GPU(cudaMemsetAsync(p.head + TOTAL_AT, 0, 128, g_ctx.s));
        column_ones<<<dim3(512, 32), 256, 0, g_ctx.s>>>(p.head, g_ctx.trace_src + CNT * M);

        auto nj = p.a.get<unsigned>(3 * ROWS + 1);
        auto dummy_root = p.a.get<U>(32);
        GPU(cudaMemsetAsync(dummy_root, 0, 32 * sizeof(U), g_ctx.s));
        sizes<<<blocks(3 * ROWS + 1), 256, 0, g_ctx.s>>>(p.x, nj);
        scan(p, nj, 3 * ROWS + 1);
        lead_bytes<<<2048, 256, 0, g_ctx.s>>>(p.h, p.x, p.head, p.mail, dummy_root, nj);
    }
    GPU(cudaStreamSynchronize(g_ctx.s));
    *out_forward_ms = elapsed(t0);

    auto stat = device::download(g_ctx.mail, 1)[0];
    if (stat.err) {
        fprintf(stderr, "q4_zk_gpu_iop_prepare err=%u\n", stat.err);
        reset_iop_state();
        return int(stat.err);
    }
    int pub_len = int(stat.public_len);
    if (pub_len <= 0 || pub_len > max_head_len) {
        fprintf(stderr, "q4_zk_gpu_iop_prepare head len %d exceeds %d\n", pub_len, max_head_len);
        reset_iop_state();
        return -2;
    }
    GPU(cudaMemcpy(out_head_buf, g_ctx.iop.head, size_t(pub_len), cudaMemcpyDeviceToHost));
    *out_head_len = pub_len;
    return 0;
}

// Phase 1: run masked 36-layer IOP (`ranges` -> `directions` -> `exact` -> `lookup::other` ->
// `pack_hist`) on GPU, populating `g_ctx.late_src` (2^26 signed i16s) for Rust to commit `C_late`!
inline int run_iop_phase1(
    const B* zk_init_seed_32,
    const U* zk_pads_u64,
    U32* out_nonce24,
    double* out_phase1_ms
) {
    need(g_ctx.iop.prepared && !g_ctx.iop.phase1_done, "iop_phase1 requires prepared state");
    auto t0 = Clock::now();

    GPU(cudaMemsetAsync(g_ctx.mail, 0, sizeof(Mail), g_ctx.s));
    GPU(cudaMemcpyAsync(g_ctx.mail->seed, zk_init_seed_32, 32, cudaMemcpyHostToDevice, g_ctx.s));
    GPU(cudaMemcpyAsync(g_ctx.iop.pads, zk_pads_u64, 7716 * sizeof(E), cudaMemcpyHostToDevice, g_ctx.s));

    g_ctx.iop.prog = new Program{
        g_ctx.iop.shape,
        g_ctx.model,
        g_ctx.trace,
        g_ctx.s,
        *g_ctx.arena,
        g_ctx.ids,
        g_ctx.mail,
        g_ctx.iop.head,
        g_ctx.iop.fields,
        g_ctx.iop.coins,
    };
    Program& p = *g_ctx.iop.prog;
    p.started = true;
    p.low_vram = true;
    p.zk_pads = g_ctx.iop.pads;
    p.zk_masked = g_ctx.iop.masked;
    p.zk_pad_cursor = 0;
    p.zk_unmasked_begin = -1;
    p.zk_unmasked_end = -1;

    Forms& f = g_ctx.iop.f;
    f.r = ranges(p, g_ctx.trace_src);
    f.a = directions(p, f.r);
    f.e = exact(p, false);
    f.test = make_test(p, f.a, g_ctx.iop.keys);
    other(p, f.test);

    // Phase-1 half of `bind_table`: build weighted histogram and pack `g_ctx.late_src`!
    g_ctx.iop.rows = Rows{p.a.get<E>(NF * T), p.a.get<E>(A * T), p.a.get<E>(A * T)};
    g_ctx.iop.hist = p.a.get<E>(CELLS);
    g_ctx.iop.sums_out = p.a.get<E>(32768);
    {
        Scope tmp(p.a);
        WeightedBins bin{empty(p, CELLS, false)};
        prepare_weights<<<blocks(A * T), 256, 0, p.s>>>(g_ctx.iop.rows, f.test);
        ff_hist<<<1024, 256, 0, p.s>>>(p.x, f.test, bin, g_ctx.iop.rows);
        att_hist<<<1024, 256, 0, p.s>>>(p.x, f.test, bin, g_ctx.iop.rows);
        pack_hist<<<32768, 256, 0, p.s>>>(
            f.test, p.model, bin, g_ctx.iop.hist, g_ctx.late_src, g_ctx.iop.sums_out);
    }

    GPU(cudaStreamSynchronize(p.s));
    *out_phase1_ms = elapsed(t0);

    auto stat = device::download(g_ctx.mail, 1)[0];
    if (stat.err) {
        fprintf(stderr, "q4_zk_gpu_iop_phase1 err=%u\n", stat.err);
        reset_iop_state();
        return int(stat.err);
    }
    U32 n24 = 0;
    GPU(cudaMemcpy(&n24, p.fields, sizeof(U32), cudaMemcpyDeviceToHost));
    *out_nonce24 = n24;
    g_ctx.iop.phase1_done = true;
    return 0;
}

// Phase 2: absorb Rust's 256-byte hiding `cm_late`, complete masked `lookup` (`price<22>`,
// `dictionary_end_raw`, 5 `fraction`s), `moments`, `matrix`, `trace_end`, and `draw(10)`.
// Returns all 7,716 clear fields, 7,716 masked fields, `nonce22`, and `chain_end[32]`.
inline int run_iop_phase2(
    const B* cm_late_256,
    U* out_clear_u64,
    U* out_masked_u64,
    U32* out_nonce22,
    B* out_chain_end_32,
    double* out_phase2_ms
) {
    need(g_ctx.iop.prepared && g_ctx.iop.phase1_done && g_ctx.iop.prog, "iop_phase2 requires phase1");
    auto t0 = Clock::now();
    Program& p = *g_ctx.iop.prog;
    Forms& f = g_ctx.iop.f;

    // Absorb 256-byte `cm_late` (16 unmasked `E` slots) + masked `o_total`!
    int cm_begin = p.nf;
    E* cm_slot = p.emit(16);
    GPU(cudaMemcpyAsync(cm_slot, cm_late_256, 256, cudaMemcpyHostToDevice, p.s));
    p.zk_unmasked_begin = cm_begin;
    p.zk_unmasked_end = cm_begin + 16;
    g_ctx.iop.cm_slot_begin = cm_begin;

    p.total<1>(p.emit(), g_ctx.iop.sums_out, 32768);

    // `price<22>` calls `draw(0)` (absorbing `cm_late` + `o_total`), emits 1 nonce slot, grinds PoW!
    g_ctx.iop.pow22_slot = p.nf;
    auto poles = price<22>(p);

    // Complete `lookup` (`dictionary_end_raw` + 5 `fraction`s + `discharge`)
    auto v = pieces();
    Column col{};
    {
        dictionary_end_raw(p, f.test, g_ctx.iop.hist, poles, g_ctx.late_src, col);
        int start = 0;
        for (size_t i = 0, j; i < v.size(); i = j) {
            j = i + 1;
            while (j < v.size() && v[j].offset) j++;
            fraction(p, f.test, v.data() + i, v.data() + j, poles, col, j == v.size(), start, g_ctx.iop.rows);
            start += v[i].n;
        }
    }
    auto g_alloc = [&]() { return p.a.get<E>(A * T); };
    Coeff o{p.a.get<E>(2 * NF * T), p.a.get<E>(2 * NF * K), g_alloc(), g_alloc(), g_alloc(),
            g_alloc(), g_alloc(), g_alloc(), g_alloc(), p.a.get<E>(1)};
    E *gTag{}, *wTag{};
    for (auto& t : v) {
        if (!t.offset) {
            gTag = p.draw();
            wTag = p.grab();
            weight_tag<<<1, 1, 0, p.s>>>(wTag, gTag, t.mix, col.unit);
        }
        t.g = gTag;
        t.w = wTag;
        int d = bits(t.n / t.step);
        if (t.kind == Gate) gate_coeff<<<blocks(t.used * K), 256, 0, p.s>>>(f.test, t, o, d);
        if (t.kind == Triangle) triangle_coeff<<<blocks(t.used * T), 256, 0, p.s>>>(t, o, d);
        if (t.kind == Diagonal) diagonal_coeff<<<blocks(t.used * T), 256, 0, p.s>>>(t, o, d);
    }
    col.g = gTag;
    col.rho = p.draw();
    o.column = col;
    auto eta = p.draw();
    discharge<<<blocks(A), 256, 0, p.s>>>(f.test, o, eta);
    f.o = o;

    f.m = moments(p, f.r, f.o);
    Query q_model{};
    f.q = matrix(p, f.r, f.e, f.test, f.o, false, &q_model);
    (void)trace_end(p, f, g_ctx.trace_src);
    // Final `draw(10)` absorbs `lin_value` (masked) and matches `ShakeMaskedIo::finish` bit-for-bit!
    (void)p.draw(10);

    GPU(cudaStreamSynchronize(p.s));
    *out_phase2_ms = elapsed(t0);

    auto stat = device::download(g_ctx.mail, 1)[0];
    if (stat.err) {
        fprintf(stderr, "q4_zk_gpu_iop_phase2 err=%u\n", stat.err);
        reset_iop_state();
        return int(stat.err);
    }
    if (p.zk_pad_cursor != 7716 || p.nf != 7734) {
        fprintf(stderr, "q4_zk_gpu_iop_phase2 slot count mismatch: pad_cursor=%d nf=%d\n",
                p.zk_pad_cursor, p.nf);
        reset_iop_state();
        return -3;
    }

    std::vector<E> h_clear(p.nf), h_masked(p.nf);
    GPU(cudaMemcpy(h_clear.data(), p.fields, size_t(p.nf) * sizeof(E), cudaMemcpyDeviceToHost));
    GPU(cudaMemcpy(h_masked.data(), p.zk_masked, size_t(p.nf) * sizeof(E), cudaMemcpyDeviceToHost));

    // Extract nonce22 and `chain_end[32]`
    U32 n22 = 0;
    std::memcpy(&n22, &h_clear[g_ctx.iop.pow22_slot], sizeof(U32));
    *out_nonce22 = n22;
    std::memcpy(out_chain_end_32, stat.seed, 32);

    // Pack the exact 7,716 clear & masked fields (skipping slot 0 = nonce24, [cm_begin, cm_begin+16), pow22_slot)
    int out_idx = 0;
    for (int i = 0; i < p.nf; i++) {
        if (i == 0 || (i >= cm_begin && i < cm_begin + 16) || i == g_ctx.iop.pow22_slot) continue;
        out_clear_u64[2 * out_idx] = h_clear[i].c0;
        out_clear_u64[2 * out_idx + 1] = h_clear[i].c1;
        out_masked_u64[2 * out_idx] = h_masked[i].c0;
        out_masked_u64[2 * out_idx + 1] = h_masked[i].c1;
        out_idx++;
    }
    need(out_idx == 7716, "packed masked field count != 7716");

    reset_iop_state();
    return 0;
}

} // namespace q4

#ifdef Q4_ZK_SHARED
extern "C" {

int q4_zk_gpu_init(const char* weights_path, const char* reg_path) {
    try {
        q4::init_context(weights_path, reg_path);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "q4_zk_gpu_init: %s\n", e.what());
        return -1;
    }
}

int q4_zk_gpu_iop_prepare(
    const uint32_t* req_words,
    int live,
    int resp,
    int keep,
    uint8_t* out_head_buf,
    int max_head_len,
    int* out_head_len,
    double* out_forward_ms
) {
    try {
        return q4::run_iop_prepare(
            req_words, live, resp, keep, out_head_buf, max_head_len, out_head_len, out_forward_ms);
    } catch (const std::exception& e) {
        fprintf(stderr, "q4_zk_gpu_iop_prepare: %s\n", e.what());
        q4::reset_iop_state();
        return -1;
    }
}

int q4_zk_gpu_iop_phase1(
    const uint8_t* zk_init_seed_32,
    const uint64_t* zk_pads_u64,
    uint32_t* out_nonce24,
    double* out_phase1_ms
) {
    try {
        return q4::run_iop_phase1(zk_init_seed_32, zk_pads_u64, out_nonce24, out_phase1_ms);
    } catch (const std::exception& e) {
        fprintf(stderr, "q4_zk_gpu_iop_phase1: %s\n", e.what());
        q4::reset_iop_state();
        return -1;
    }
}

int q4_zk_gpu_iop_phase2(
    const uint8_t* cm_late_256,
    uint64_t* out_clear_u64,
    uint64_t* out_masked_u64,
    uint32_t* out_nonce22,
    uint8_t* out_chain_end_32,
    double* out_phase2_ms
) {
    try {
        return q4::run_iop_phase2(
            cm_late_256, out_clear_u64, out_masked_u64, out_nonce22, out_chain_end_32, out_phase2_ms);
    } catch (const std::exception& e) {
        fprintf(stderr, "q4_zk_gpu_iop_phase2: %s\n", e.what());
        q4::reset_iop_state();
        return -1;
    }
}

int q4_zk_gpu_generate(
    const uint32_t* prompt_ids,
    int prompt_len,
    int max_new,
    uint32_t* out_ids,
    int* out_total_len
) {
    try {
        return q4::run_generate(prompt_ids, prompt_len, max_new, out_ids, out_total_len);
    } catch (const std::exception& e) {
        fprintf(stderr, "q4_zk_gpu_generate: %s\n", e.what());
        return -1;
    }
}

int q4_zk_gpu_infer_extract(
    const uint32_t* req_words,
    int live,
    int resp,
    int keep,
    uint32_t* edit_u,
    uint16_t* edit_j,
    int8_t* edit_sgn,
    int max_edits,
    int* out_edits,
    uint32_t* jump_u,
    uint16_t* jump_j,
    int8_t* jump_v,
    int max_jumps,
    int* out_jumps,
    uint16_t* sl_pos,
    uint32_t* sl_wid,
    int64_t* sl_wraw,
    uint32_t* sl_cid,
    int64_t* sl_craw,
    int max_sl,
    int* out_sl,
    uint8_t* cnt_bits_out,
    int cnt_bits_len,
    int* out_matches,
    double* out_forward_ms
) {
    try {
        int rc = q4::run_infer_and_populate_cnt(req_words, live, resp, keep, out_forward_ms);
        if (rc != 0) return rc;

        auto dirs = device::download(q4::g_ctx.trace.dirs, q4::ST * q4::T);
        auto top = device::download(q4::g_ctx.trace.top, q4::T * 20);

        int ne = 0, nj = 0;
        for (int u = 0; u < q4::ST * q4::T; u++) {
            for (int e = 0; e < 2; e++) {
                int ev = dirs[u].edit[e];
                if (ev != 0 && ne < max_edits) {
                    edit_u[ne] = uint32_t(u);
                    edit_j[ne] = uint16_t(abs(ev) - 1);
                    edit_sgn[ne] = ev < 0 ? -1 : 1;
                    ne++;
                }
            }
            for (int k = 0; k < dirs[u].nj; k++) {
                if (nj < max_jumps) {
                    jump_u[nj] = uint32_t(u);
                    jump_j[nj] = dirs[u].j[k];
                    jump_v[nj] = dirs[u].v[k];
                    nj++;
                }
            }
        }
        int first = live - resp;
        int ns = 0, matches = 0;
        for (int i = 0; i < resp; i++) {
            int pos = first + i;
            auto win = top[20 * pos];
            if (uint32_t(win.id) == req_words[6 + first + 1 + i]) matches++;
            for (int c = 0; c < 20; c++) {
                if (ns < max_sl) {
                    auto cand = top[20 * pos + c];
                    sl_pos[ns] = uint16_t(pos);
                    sl_wid[ns] = uint32_t(win.id);
                    sl_wraw[ns] = win.score;
                    sl_cid[ns] = uint32_t(cand.id);
                    sl_craw[ns] = cand.score;
                    ns++;
                }
            }
        }
        if (cnt_bits_out && cnt_bits_len > 0) {
            q4::Scope sc(*q4::g_ctx.arena);
            auto d_bits = q4::g_ctx.arena->get<q4::B>(cnt_bits_len);
            q4::zk_extract_cnt_bits<<<q4::blocks(cnt_bits_len), 256, 0, q4::g_ctx.s>>>(
                q4::g_ctx.trace, cnt_bits_len, d_bits);
            GPU(cudaMemcpyAsync(cnt_bits_out, d_bits, size_t(cnt_bits_len), cudaMemcpyDeviceToHost, q4::g_ctx.s));
            GPU(cudaStreamSynchronize(q4::g_ctx.s));
        }
        *out_edits = ne;
        *out_jumps = nj;
        *out_sl = ns;
        *out_matches = matches;
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "q4_zk_gpu_infer_extract: %s\n", e.what());
        return -1;
    }
}

int q4_zk_gpu_download_group(int group_idx, int16_t* dst, size_t len) {
    try {
        size_t live = 0;
        q4::S* src = q4::group_ptr(group_idx, live);
        q4::need(len <= live, "download_group len exceeds live");
        GPU(cudaMemcpy(dst, src, len * sizeof(int16_t), cudaMemcpyDeviceToHost));
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "q4_zk_gpu_download_group: %s\n", e.what());
        return -1;
    }
}

int q4_zk_gpu_upload_group(int group_idx, const int16_t* src, size_t len) {
    try {
        size_t live = 0;
        q4::S* dst = q4::group_ptr(group_idx, live);
        q4::need(len <= live, "upload_group len exceeds live");
        GPU(cudaMemcpy(dst, src, len * sizeof(int16_t), cudaMemcpyHostToDevice));
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "q4_zk_gpu_upload_group: %s\n", e.what());
        return -1;
    }
}

int q4_zk_gpu_eval_mle(
    int group_idx,
    const uint64_t* point_u64,
    int n_vars,
    uint64_t* out_u64
) {
    try {
        size_t live = 0;
        const q4::S* src = q4::group_ptr(group_idx, live);
        q4::need(n_vars >= 2 && n_vars <= 32, "invalid n_vars");
        int n_lo = n_vars / 2;
        int n_hi = n_vars - n_lo;
        int len_lo = 1 << n_lo;
        int len_hi = 1 << n_hi;
        int grid = std::min(len_hi, 4096);
        q4::Scope sc(*q4::g_ctx.arena);
        auto d_pt = q4::g_ctx.arena->get<q4::E>(n_vars);
        auto d_eq_lo = q4::g_ctx.arena->get<q4::E>(len_lo);
        auto d_eq_hi = q4::g_ctx.arena->get<q4::E>(len_hi);
        auto d_part = q4::g_ctx.arena->get<q4::E>(grid);
        auto d_out = q4::g_ctx.arena->get<q4::E>(1);
        GPU(cudaMemcpyAsync(d_pt, point_u64, size_t(n_vars) * 16, cudaMemcpyHostToDevice, q4::g_ctx.s));
        q4::expand_eq<<<q4::blocks(len_lo), 256, 0, q4::g_ctx.s>>>(d_eq_lo, d_pt, n_lo, len_lo);
        q4::expand_eq<<<q4::blocks(len_hi), 256, 0, q4::g_ctx.s>>>(d_eq_hi, d_pt + n_lo, n_hi, len_hi);
        GPU(cudaMemsetAsync(d_part, 0, size_t(grid) * sizeof(q4::E), q4::g_ctx.s));
        q4::zk_eval_mle_kernel<<<grid, 256, 0, q4::g_ctx.s>>>(
            src, live, d_eq_lo, len_lo, d_eq_hi, len_hi, d_part);
        q4::sum_columns<1><<<1, 256, 0, q4::g_ctx.s>>>(d_out, d_part, grid);
        GPU(cudaMemcpyAsync(out_u64, d_out, 16, cudaMemcpyDeviceToHost, q4::g_ctx.s));
        GPU(cudaStreamSynchronize(q4::g_ctx.s));
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "q4_zk_gpu_eval_mle: %s\n", e.what());
        return -1;
    }
}

int q4_zk_gpu_project_emb(const uint64_t* proj_vec_u64, uint64_t* out_emb_u64) {
    try {
        q4::Scope sc(*q4::g_ctx.arena);
        auto d_proj = q4::g_ctx.arena->get<q4::E>(q4::H);
        auto d_out = q4::g_ctx.arena->get<q4::E>(1 << 18);
        GPU(cudaMemcpyAsync(d_proj, proj_vec_u64, size_t(q4::H) * 16, cudaMemcpyHostToDevice, q4::g_ctx.s));
        q4::zk_project_emb_kernel<<<q4::blocks(size_t(1 << 18) * 32), 256, 0, q4::g_ctx.s>>>(
            q4::g_ctx.model, d_proj, d_out);
        GPU(cudaMemcpyAsync(out_emb_u64, d_out, size_t(1 << 18) * 16, cudaMemcpyDeviceToHost, q4::g_ctx.s));
        GPU(cudaStreamSynchronize(q4::g_ctx.s));
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "q4_zk_gpu_project_emb: %s\n", e.what());
        return -1;
    }
}

int q4_zk_gpu_pack(
    int group_idx,
    int d,
    int pos,
    int blocks_count,
    const uint64_t* weights_u64,
    int weights_len,
    uint64_t* out_u64
) {
    try {
        size_t live = 0;
        const q4::S* src = q4::group_ptr(group_idx, live);
        int stride_v = weights_len / pos;
        int width = d / stride_v;
        size_t out_elems = size_t(blocks_count) * size_t(width);
        q4::Scope sc(*q4::g_ctx.arena);
        auto d_w = q4::g_ctx.arena->get<q4::E>(weights_len);
        auto d_o = q4::g_ctx.arena->get<q4::E>(out_elems);
        GPU(cudaMemcpyAsync(d_w, weights_u64, size_t(weights_len) * 16, cudaMemcpyHostToDevice, q4::g_ctx.s));
        int grid = q4::blocks(out_elems * 32);
        q4::zk_pack_warp_kernel<<<grid, 256, 0, q4::g_ctx.s>>>(
            src, live, d, pos, blocks_count, stride_v, width, d_w, d_o);
        GPU(cudaMemcpyAsync(out_u64, d_o, out_elems * 16, cudaMemcpyDeviceToHost, q4::g_ctx.s));
        GPU(cudaStreamSynchronize(q4::g_ctx.s));
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "q4_zk_gpu_pack: %s\n", e.what());
        return -1;
    }
}

int q4_zk_gpu_fold_csr(
    int group_idx,
    int d,
    int pos,
    int blocks_count,
    const uint32_t* row_starts,
    const uint32_t* positions,
    const int8_t* coeffs,
    int nnz,
    int32_t* out_i32
) {
    try {
        size_t live = 0;
        const q4::S* src = q4::group_ptr(group_idx, live);
        size_t out_elems = size_t(pos) * size_t(d);
        q4::Scope sc(*q4::g_ctx.arena);
        auto d_rs = q4::g_ctx.arena->get<uint32_t>(size_t(blocks_count) + 1);
        auto d_pos = q4::g_ctx.arena->get<uint32_t>(std::max(1, nnz));
        auto d_c = q4::g_ctx.arena->get<int8_t>(std::max(1, nnz));
        auto d_o = q4::g_ctx.arena->get<int32_t>(out_elems);
        auto d_ov = q4::g_ctx.arena->get<unsigned>(1);
        GPU(cudaMemsetAsync(d_ov, 0, sizeof(unsigned), q4::g_ctx.s));
        GPU(cudaMemcpyAsync(d_rs, row_starts, (size_t(blocks_count) + 1) * 4, cudaMemcpyHostToDevice, q4::g_ctx.s));
        if (nnz > 0) {
            GPU(cudaMemcpyAsync(d_pos, positions, size_t(nnz) * 4, cudaMemcpyHostToDevice, q4::g_ctx.s));
            GPU(cudaMemcpyAsync(d_c, coeffs, size_t(nnz), cudaMemcpyHostToDevice, q4::g_ctx.s));
        }
        if (d >= 256 && d <= 2048 && (d & 255) == 0) {
            q4::zk_fold_csr_smem_kernel<<<pos, 256, size_t(2 * d) * sizeof(int32_t), q4::g_ctx.s>>>(
                src, live, d, pos, blocks_count, d_rs, d_pos, d_c, d_o, d_ov);
        } else {
            q4::zk_fold_csr_kernel<<<q4::blocks(out_elems), 256, 0, q4::g_ctx.s>>>(
                src, live, d, pos, blocks_count, d_rs, d_pos, d_c, d_o, d_ov);
        }
        unsigned ov = 0;
        GPU(cudaMemcpyAsync(out_i32, d_o, out_elems * 4, cudaMemcpyDeviceToHost, q4::g_ctx.s));
        GPU(cudaMemcpyAsync(&ov, d_ov, sizeof(unsigned), cudaMemcpyDeviceToHost, q4::g_ctx.s));
        GPU(cudaStreamSynchronize(q4::g_ctx.s));
        if (ov) {
            fprintf(stderr, "q4_zk_gpu_fold_csr: i32 overflow in group %d\n", group_idx);
            return -2;
        }
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "q4_zk_gpu_fold_csr: %s\n", e.what());
        return -1;
    }
}

int q4_zk_gpu_commit_inner(
    int group_idx,
    int ring_d,
    int n_a,
    int pos_per_block,
    int row_width,
    int live_blocks,
    const uint64_t* a_coeffs_u64,
    uint64_t* out_coeffs_u64
) {
    try {
        size_t live = 0;
        const q4::S* src = q4::group_ptr(group_idx, live);
        q4::zk_crt::run_commit_inner_i16(
            src,
            live,
            static_cast<uint32_t>(ring_d),
            static_cast<uint32_t>(n_a),
            static_cast<uint32_t>(pos_per_block),
            static_cast<uint32_t>(row_width),
            static_cast<uint32_t>(live_blocks),
            a_coeffs_u64,
            out_coeffs_u64,
            *q4::g_ctx.arena,
            q4::g_ctx.s
        );
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "q4_zk_gpu_commit_inner(group=%d): %s\n", group_idx, e.what());
        return -1;
    }
}

int q4_zk_gpu_adv_bool_init(const uint64_t* packed_tables_u64) {
    try {
        q4::zk_s2::init_bool(q4::g_ctx.adv_src, packed_tables_u64, *q4::g_ctx.arena, q4::g_ctx.s);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "q4_zk_gpu_adv_bool_init: %s\n", e.what());
        return -1;
    }
}

int q4_zk_gpu_adv_open_init(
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
    const uint64_t* rw_pool_u64
) {
    try {
        q4::zk_s2::init_open(
            q4::g_ctx.adv_src,
            n_full,
            full_lo_u64,
            full_shi_u64,
            n_groups,
            grp_off,
            grp_len,
            grp_beg,
            grp_end,
            n_stripes,
            stripe_rw_off,
            stripe_scale_u64,
            rw_pool_len,
            rw_pool_u64,
            *q4::g_ctx.arena,
            q4::g_ctx.s
        );
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "q4_zk_gpu_adv_open_init: %s\n", e.what());
        return -1;
    }
}

int q4_zk_gpu_sc_round_deg3(int half, uint64_t* out3_u64) {
    try {
        q4::zk_s2::round_deg3(half, out3_u64, q4::g_ctx.s);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "q4_zk_gpu_sc_round_deg3: %s\n", e.what());
        return -1;
    }
}

int q4_zk_gpu_sc_round_deg2(int half, uint64_t* out2_u64) {
    try {
        q4::zk_s2::round_deg2(half, out2_u64, q4::g_ctx.s);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "q4_zk_gpu_sc_round_deg2: %s\n", e.what());
        return -1;
    }
}

int q4_zk_gpu_sc_fold(int half, const uint64_t* r_u64) {
    try {
        q4::zk_s2::fold(half, r_u64, q4::g_ctx.s);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "q4_zk_gpu_sc_fold: %s\n", e.what());
        return -1;
    }
}

int q4_zk_gpu_sc_download_tail(int cur_len, uint64_t* out_w_u64, uint64_t* out_a_u64) {
    try {
        q4::zk_s2::download_tail_and_end(cur_len, out_w_u64, out_a_u64, *q4::g_ctx.arena, q4::g_ctx.s);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "q4_zk_gpu_sc_download_tail: %s\n", e.what());
        return -1;
    }
}

} // extern "C"
#else

int main(int argc, char** argv) try {
    setbuf(stdout, nullptr);
    if (argc < 2) {
        fprintf(stderr,
            "Usage:\n"
            "  zk_gen generate WEIGHTS REG PROMPT_IDS_TXT OUT_IDS_TXT MAX_NEW\n"
            "  zk_gen trace    WEIGHTS REG REQUEST_BIN LIVE RESP KEEP OUT_DIR\n");
        return 2;
    }
    std::string mode = argv[1];
    if (mode == "generate") {
        q4::need(argc == 7, "zk_gen generate WEIGHTS REG PROMPT_IDS_TXT OUT_IDS_TXT MAX_NEW");
        q4::init_context(argv[2], argv[3]);
        std::vector<q4::U32> prompt;
        {
            std::ifstream in(argv[4]);
            q4::need(bool(in), "open prompt ids");
            q4::U32 tok;
            while (in >> tok) prompt.push_back(tok);
        }
        int max_new = std::stoi(argv[6]);
        std::vector<q4::U32> out(q4::T + 8, 0);
        int total_len = 0;
        auto t0 = q4::Clock::now();
        int rc = q4::run_generate(prompt.data(), int(prompt.size()), max_new, out.data(), &total_len);
        double ms = q4::elapsed(t0);
        q4::need(rc == 0, "generation failed");
        {
            std::ofstream f(argv[5]);
            q4::need(bool(f), "open output ids");
            for (int i = 0; i < total_len; i++) {
                if (i) f << ' ';
                f << out[i];
            }
            f << '\n';
        }
        printf("generated prompt=%zu response=%d total=%d ms=%.3f vram=%zu\n",
               prompt.size(), total_len - int(prompt.size()), total_len, ms, device::device_used());
        return 0;
    } else if (mode == "trace") {
        q4::need(argc == 9, "zk_gen trace WEIGHTS REG REQUEST_BIN LIVE RESP KEEP OUT_DIR");
        q4::init_context(argv[2], argv[3]);
        std::vector<q4::U32> req(q4::T + 8, 0);
        {
            std::ifstream in(argv[4], std::ios::binary);
            q4::need(bool(in.read(reinterpret_cast<char*>(req.data()), (q4::T + 8) * 4)), "read request");
        }
        int live = std::stoi(argv[5]);
        int resp = std::stoi(argv[6]);
        int keep = std::stoi(argv[7]);
        std::string out_dir = argv[8];

        double fwd_ms = 0.0;
        int rc = q4::run_infer_and_populate_cnt(req.data(), live, resp, keep, &fwd_ms);
        q4::need(rc == 0, "infer failed");

        auto dirs = device::download(q4::g_ctx.trace.dirs, q4::ST * q4::T);
        auto top = device::download(q4::g_ctx.trace.top, q4::T * 20);
        int edits = 0, jumps = 0, shortlists = resp * 20, matches = 0;
        {
            std::ofstream fe(out_dir + "/edits.bin", std::ios::binary);
            for (int u = 0; u < q4::ST * q4::T; u++) {
                for (int e = 0; e < 2; e++) {
                    int ev = dirs[u].edit[e];
                    if (ev != 0) {
                        uint32_t uu = uint32_t(u);
                        uint16_t jj = uint16_t(abs(ev) - 1);
                        int8_t sgn = ev < 0 ? -1 : 1;
                        fe.write(reinterpret_cast<const char*>(&uu), 4);
                        fe.write(reinterpret_cast<const char*>(&jj), 2);
                        fe.write(reinterpret_cast<const char*>(&sgn), 1);
                        edits++;
                    }
                }
            }
        }
        {
            std::ofstream fj(out_dir + "/jumps.bin", std::ios::binary);
            for (int u = 0; u < q4::ST * q4::T; u++) {
                for (int k = 0; k < dirs[u].nj; k++) {
                    uint32_t uu = uint32_t(u);
                    uint16_t jj = dirs[u].j[k];
                    int8_t vv = dirs[u].v[k];
                    fj.write(reinterpret_cast<const char*>(&uu), 4);
                    fj.write(reinterpret_cast<const char*>(&jj), 2);
                    fj.write(reinterpret_cast<const char*>(&vv), 1);
                    jumps++;
                }
            }
        }
        {
            std::ofstream fs(out_dir + "/shortlists.bin", std::ios::binary);
            int first = live - resp;
            for (int i = 0; i < resp; i++) {
                int pos = first + i;
                auto win = top[20 * pos];
                if (q4::U32(win.id) == req[6 + first + 1 + i]) matches++;
                for (int c = 0; c < 20; c++) {
                    auto cand = top[20 * pos + c];
                    uint16_t p16 = uint16_t(pos);
                    uint32_t wid = uint32_t(win.id);
                    int64_t wraw = win.score;
                    uint32_t cid = uint32_t(cand.id);
                    int64_t craw = cand.score;
                    fs.write(reinterpret_cast<const char*>(&p16), 2);
                    fs.write(reinterpret_cast<const char*>(&wid), 4);
                    fs.write(reinterpret_cast<const char*>(&wraw), 8);
                    fs.write(reinterpret_cast<const char*>(&cid), 4);
                    fs.write(reinterpret_cast<const char*>(&craw), 8);
                }
            }
        }
        {
            q4::Scope sc(*q4::g_ctx.arena);
            int n_bits = 1 << 14;
            auto d_bits = q4::g_ctx.arena->get<q4::B>(n_bits);
            q4::zk_extract_cnt_bits<<<q4::blocks(n_bits), 256, 0, q4::g_ctx.s>>>(
                q4::g_ctx.trace, n_bits, d_bits);
            GPU(cudaStreamSynchronize(q4::g_ctx.s));
            auto bits = device::download(d_bits, n_bits);
            std::ofstream fb(out_dir + "/cnt_bits.bin", std::ios::binary);
            fb.write(reinterpret_cast<const char*>(bits.data()), bits.size());
        }
        if (std::getenv("Q4_DUMP_SIGNED")) {
            auto t_dump = q4::Clock::now();
            auto tr_host = device::download(q4::g_ctx.trace_src, size_t(q4::NSIGNED));
            {
                std::ofstream ft(out_dir + "/trace.i16", std::ios::binary);
                ft.write(reinterpret_cast<const char*>(tr_host.data()), tr_host.size() * sizeof(q4::S));
            }
            auto late_host = device::download(q4::g_ctx.late_src, size_t(8 * q4::CELLS));
            {
                std::ofstream fl(out_dir + "/late.i16", std::ios::binary);
                fl.write(reinterpret_cast<const char*>(late_host.data()), late_host.size() * sizeof(q4::S));
            }
            printf("dumped_signed_ms=%.3f\n", q4::elapsed(t_dump));
        }
        printf("trace_ok live=%d resp=%d matches=%d/%d edits=%d jumps=%d shortlists=%d forward_ms=%.3f vram=%zu\n",
               live, resp, matches, resp, edits, jumps, shortlists, fwd_ms, device::device_used());
        return 0;
    }
    fprintf(stderr, "unknown mode: %s\n", mode.c_str());
    return 2;
} catch (const std::exception& e) {
    fprintf(stderr, "zk_gen: %s\n", e.what());
    return 1;
}
#endif
