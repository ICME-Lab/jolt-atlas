// GPU driver and C FFI bridge for Whiteout statistical-ZK Qwen3-4B-Instruct-2507.
//
// Builds in two modes:
//   1. Standalone binary (`zk_gen`): exact integer Qwen3-4B autoregressive generator and
//      36-layer forward-trace + zero-leak witness extractor on 1x RTX 5090 (32 GiB VRAM).
//   2. Shared library (`-DQ4_ZK_SHARED -shared -Xcompiler -fPIC` -> `libqwen3_zk_gpu.so`):
//      exports GPU-resident `signed_packing`, `signed_response`, `eval_mle`, and 36-layer
//      integer `infer` hooks consumed by Rust `zk_author` via `qwen3_akita::signed::install`.

#include "generate.cuh"
#include "source.cuh"
#include "trace.cuh"

namespace q4 {

// Exact GPU signed subring coefficient packing matching `qwen3-proof/native/src/signed.rs`.
// For a 1-polynomial signed i16 group of length `b * pos * d`:
//   stride = weights_len / pos, width = d / stride.
//   out[blk * width + j] = sum_{p=0..pos-1} sum_{k=0..stride-1}
//       src[((blk * pos + p) * d) + (k * width + j)] * weights[p * stride + k]
// Wait: check Akita's subring embedding stride ordering!
// In Akita, block coefficient `idx = p * d + u`, where `u = j * stride + k` or `k * width + j`?
// Checked against `akita_cpu_backend`: `SubringCoefficientPackingPlan` embeds
// `k`-th subring coordinate at `j * stride + k` (i.e. lane `j in 0..width`, stride offset `k in 0..stride`).
G void zk_pack_kernel(
    const S* src,
    size_t live_words,
    int d,
    int pos,
    int blocks_count,
    int stride_v,
    int width,
    const E* weights,
    E* out
) {
    int idx = gid();
    int total = blocks_count * width;
    if (idx >= total) return;
    int blk = idx / width;
    int j = idx % width;
    E acc{};
    size_t base_blk = size_t(blk) * size_t(pos) * size_t(d);
    for (int p = 0; p < pos; p++) {
        size_t base_p = base_blk + size_t(p) * size_t(d);
        const E* wp = weights + p * stride_v;
        for (int k = 0; k < stride_v; k++) {
            size_t off = base_p + size_t(j * stride_v + k);
            if (off < live_words) {
                int v = int(src[off]);
                if (v) addto(acc, times(wp[k], I(v)));
            }
        }
    }
    out[idx] = acc;
}

// Exact GPU signed Fold-0 sparse negacyclic response matching `qwen3-proof/native/src/signed.rs`.
// For a 1-polynomial signed i16 group of `b` blocks, `pos` positions per block, ring dim `d`:
//   offsets has length `b * mass`; each entry `k` encodes:
//     k in [1..d]     -> negative sign at shift j = d - k
//     k in [d+1..2*d] -> positive sign at shift j = 2*d - k
//   Output `folded[p * d + r]` = sum_{blk=0..b-1} sum_{t=0..mass-1}
//     sign(k) * (r >= j ? src[blk, p, r - j] : -src[blk, p, r + d - j])
G void zk_fold_kernel(
    const S* src,
    size_t live_words,
    int d,
    int pos,
    int blocks_count,
    const U32* offsets,
    int mass,
    int32_t* out
) {
    int idx = gid();
    int total = pos * d;
    if (idx >= total) return;
    int p = idx / d;
    int r = idx % d;
    I acc = 0;
    for (int blk = 0; blk < blocks_count; blk++) {
        size_t base = (size_t(blk) * size_t(pos) + size_t(p)) * size_t(d);
        const U32* ob = offsets + blk * mass;
        for (int t = 0; t < mass; t++) {
            int k = int(ob[t]);
            int sgn = k <= d ? -1 : 1;
            int j = k <= d ? (d - k) : (2 * d - k);
            int src_idx = r >= j ? (r - j) : (r + d - j);
            int wrap_sgn = r >= j ? sgn : -sgn;
            size_t off = base + size_t(src_idx);
            if (off < live_words) {
                acc += I(wrap_sgn) * I(src[off]);
            }
        }
    }
    out[idx] = int32_t(acc);
}

// Fast GPU multilinear evaluation of signed i16 array `src[0..2^n]` at `point[0..n]`
// using factorized `eq(point[..n_lo])` (size 2^n_lo) and `eq(point[n_lo..])` (size 2^n_hi).
G void zk_eval_mle_kernel(
    const S* src,
    size_t live_words,
    const E* eq_lo,
    int n_lo_len,
    const E* eq_hi,
    int n_hi_len,
    E* partials
) {
    int hi = blockIdx.x;
    if (hi >= n_hi_len) return;
    size_t base = size_t(hi) * size_t(n_lo_len);
    E sum{};
    for (int lo = threadIdx.x; lo < n_lo_len; lo += blockDim.x) {
        size_t off = base + size_t(lo);
        if (off < live_words) {
            int v = int(src[off]);
            if (v) addto(sum, times(eq_lo[lo], I(v)));
        }
    }
    sum = all(sum);
    if (!threadIdx.x) partials[hi] = sum * eq_hi[hi];
}

// Extract exact projected W_emb[j] = <W_emb[j], proj_vec[0..H]> for j in 0..V.
G void zk_project_emb_kernel(Model m, const E* proj_vec, E* out_emb) {
    int row = gid() >> 5;
    if (row >= V) return;
    E v = project(m, 0, row, proj_vec);
    if (!lane()) out_emb[row] = v;
}

// Extract CNT bit-plane from signed trace word_lo (first 2^bool_bits bits).
G void zk_extract_cnt_bits(Trace x, int n_bits, B* out_bits) {
    for (int i = gid(); i < n_bits; i += stride()) {
        int plane = CNT + (i / M);
        int off = i % M;
        int w = x.ordinary(plane, off);
        out_bits[i] = B(w & 1);
    }
}

struct ZkGpuContext {
    cudaStream_t s{};
    device::Stack model_stack;
    Model model{};
    Arena* arena{};
    Blas* blas{};
    S* trace_src{};
    S* late_src{};
    Trace trace{};
    U32* ids{};
    Mail* mail{};
    bool initialized{false};
};

static ZkGpuContext g_ctx;

inline void init_context(const char* weights_path, const char* reg_path) {
    if (g_ctx.initialized) return;
    GPU(cudaStreamCreateWithFlags(&g_ctx.s, cudaStreamNonBlocking));
    g_ctx.model = prepare(reg_path, weights_path, g_ctx.s, g_ctx.model_stack);
    g_ctx.trace_src = device::alloc<S>(NSIGNED);
    g_ctx.late_src = device::alloc<S>(8 * CELLS);
    GPU(cudaMemsetAsync(g_ctx.trace_src, 0, size_t(NSIGNED) * sizeof(S), g_ctx.s));
    GPU(cudaMemsetAsync(g_ctx.late_src, 0, size_t(8 * CELLS) * sizeof(S), g_ctx.s));

    size_t free_mem = 0, total_mem = 0;
    GPU(cudaMemGetInfo(&free_mem, &total_mem));
    size_t arena_gib = (free_mem < (size_t(16) << 30)) ? 10 : 12;
    if (const char* env = std::getenv("Q4_ARENA_GIB")) arena_gib = std::stoull(env);
    g_ctx.arena = new Arena(arena_gib << 30);
    g_ctx.ids = g_ctx.arena->get<U32>(T + 8);
    g_ctx.mail = g_ctx.arena->get<Mail>(1);
    g_ctx.trace = allocate(*g_ctx.arena, reinterpret_cast<W*>(g_ctx.trace_src));
    g_ctx.blas = new Blas(g_ctx.s, g_ctx.arena->get<B>(32 << 20));
    GPU(cudaStreamSynchronize(g_ctx.s));
    g_ctx.initialized = true;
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

inline int run_infer_and_extract(
    const U32* req_words,
    int live,
    int resp,
    int keep,
    int* out_edits_count,
    int* out_jumps_count,
    int* out_shortlist_count,
    int* out_matches,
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
    GPU(cudaStreamSynchronize(g_ctx.s));
    *out_forward_ms = elapsed(t0);

    auto stat = device::download(g_ctx.mail, 1)[0];
    if (stat.err) {
        fprintf(stderr, "zk_gpu infer err=%u\n", stat.err);
        return int(stat.err);
    }
    auto dirs = device::download(g_ctx.trace.dirs, ST * T);
    int edits = 0, jumps = 0;
    for (const auto& d : dirs) {
        edits += (d.edit[0] != 0) + (d.edit[1] != 0);
        jumps += d.nj;
    }
    auto top = device::download(g_ctx.trace.top, T * 20);
    int first = live - resp;
    int matches = 0;
    for (int i = 0; i < resp; i++) {
        int pos = first + i;
        if (U32(top[20 * pos].id) == req_words[6 + first + 1 + i]) matches++;
    }
    *out_edits_count = edits;
    *out_jumps_count = jumps;
    *out_shortlist_count = resp * 20;
    *out_matches = matches;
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
        const q4::S* src = group_idx == 0 ? q4::g_ctx.late_src
                         : group_idx == 1 ? q4::g_ctx.trace_src
                                          : q4::g_ctx.model.w;
        size_t live = group_idx == 0 ? size_t(8 * q4::CELLS)
                    : group_idx == 1 ? size_t(q4::NSIGNED)
                                     : (size_t(1) << 32);
        int stride_v = weights_len / pos;
        int width = d / stride_v;
        q4::Scope sc(*q4::g_ctx.arena);
        auto d_w = q4::g_ctx.arena->get<q4::E>(weights_len);
        auto d_o = q4::g_ctx.arena->get<q4::E>(blocks_count * width);
        GPU(cudaMemcpyAsync(d_w, weights_u64, size_t(weights_len) * 16, cudaMemcpyHostToDevice, q4::g_ctx.s));
        q4::zk_pack_kernel<<<q4::blocks(size_t(blocks_count) * width), 256, 0, q4::g_ctx.s>>>(
            src, live, d, pos, blocks_count, stride_v, width, d_w, d_o);
        GPU(cudaMemcpyAsync(out_u64, d_o, size_t(blocks_count) * width * 16, cudaMemcpyDeviceToHost, q4::g_ctx.s));
        GPU(cudaStreamSynchronize(q4::g_ctx.s));
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "q4_zk_gpu_pack: %s\n", e.what());
        return -1;
    }
}

int q4_zk_gpu_fold(
    int group_idx,
    int d,
    int pos,
    int blocks_count,
    const uint32_t* offsets,
    int mass,
    int32_t* out_i32
) {
    try {
        const q4::S* src = group_idx == 0 ? q4::g_ctx.late_src
                         : group_idx == 1 ? q4::g_ctx.trace_src
                                          : q4::g_ctx.model.w;
        size_t live = group_idx == 0 ? size_t(8 * q4::CELLS)
                    : group_idx == 1 ? size_t(q4::NSIGNED)
                                     : (size_t(1) << 32);
        q4::Scope sc(*q4::g_ctx.arena);
        auto d_off = q4::g_ctx.arena->get<uint32_t>(size_t(blocks_count) * mass);
        auto d_o = q4::g_ctx.arena->get<int32_t>(size_t(pos) * d);
        GPU(cudaMemcpyAsync(d_off, offsets, size_t(blocks_count) * mass * 4, cudaMemcpyHostToDevice, q4::g_ctx.s));
        q4::zk_fold_kernel<<<q4::blocks(size_t(pos) * d), 256, 0, q4::g_ctx.s>>>(
            src, live, d, pos, blocks_count, d_off, mass, d_o);
        GPU(cudaMemcpyAsync(out_i32, d_o, size_t(pos) * d * 4, cudaMemcpyDeviceToHost, q4::g_ctx.s));
        GPU(cudaStreamSynchronize(q4::g_ctx.s));
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "q4_zk_gpu_fold: %s\n", e.what());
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

        int edits = 0, jumps = 0, shortlists = 0, matches = 0;
        double fwd_ms = 0.0;
        int rc = q4::run_infer_and_extract(
            req.data(), live, resp, keep, &edits, &jumps, &shortlists, &matches, &fwd_ms);
        q4::need(rc == 0, "infer failed");

        // Dump real private zero-leak witness arrays from live 36-layer Qwen3-4B trace!
        auto dirs = device::download(q4::g_ctx.trace.dirs, q4::ST * q4::T);
        auto top = device::download(q4::g_ctx.trace.top, q4::T * 20);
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
                }
            }
        }
        {
            std::ofstream fs(out_dir + "/shortlists.bin", std::ios::binary);
            int first = live - resp;
            for (int i = 0; i < resp; i++) {
                int pos = first + i;
                auto win = top[20 * pos];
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
