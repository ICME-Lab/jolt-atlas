# Qwen3-4B-Instruct-2507 with Akita

The research release checks a supplied prompt and response under a fixed integer model. One request can cover 1024 source positions including prefill and the final prediction. On one H100 80GB HBM3 the supplied history takes about 834 ms for 1001 predictions after setup (1200 predictions/s, 41.74 GiB VRAM), and on one consumer RTX 5090 32GB it takes about 850 ms (1177 predictions/s, 28.74 GiB VRAM). Its single proof is 259407 bytes. The long-context experiments use a different, incomplete statement.

## Documentation

- [Architecture](docs/architecture.md) · [Proof protocol](docs/protocol.md) · [Soundness](docs/security.md)
- [GPU benchmarks](docs/benchmarks.md) · [Integer model quality](docs/quantization.md) · [Reproduction](docs/reproduction.md)
## Verify the included examples

Run these commands in `qwen3-4b-proof`. At the top of the distribution, `./demo.sh check` also works directly. Rustup with Rust 1.99.1 installed, Python 3.11 or newer, Bash, tar and a host C toolchain are required. The distribution includes the locked Cargo sources, Akita archive, registration and five example proofs. Verification works offline without a model checkpoint or CUDA. The repository checkout needs access to its locked dependencies on first build.

```sh
./demo.sh check
./demo.sh verify demo/history.json demo/history.proof
./demo.sh verify-pair demo/history.json demo/history-pair.proof
./demo.sh report demo/sum.json demo/sum.proof
```

The strict commands require every response token and the stopping boundary to agree. The report command validates the evidence and prints predictions, matches, the first disagreement if any, the boundary and `generated`. An authenticated mismatch can produce a successful report. Use the strict command for acceptance. The verifier trusts a registration with SHA-256 `7d186eb754fc37d88da405c70c0f9340747ab92f0e16c21c861bc5348563b153`, pinned independently in the source. Keep the expected digest outside untrusted requests.

The input JSON contains nonempty arrays `prompt` and `response` of IDs in 0 through 151935. Their total length minus one is the number of positions. Set `limit` to an integer between the response length and 1024 inclusive. A stop ID (151643 or 151645) must appear only at the end. Without a final stop the length must equal the limit. A disagreement never shortens the computation.

The policy is `"greedy"` or `{"sample":{"seed":42,"key":17}}` with two public unsigned 32-bit integers. The reader applies the policy to the exact certified leaders. Ties use the lower ID. Sampling uses the first 20, temperature 0.7, a cumulative 0.8 cutoff within those 20 and the deterministic SHA-256 tape in `src/policy.rs`. The proof is about token IDs. The tokenizer digest is checked during model conversion.

## Generate on an H100 or RTX 5090

From a checkout, run the following in `qwen3-4b-proof` on Linux with an H100 80 GB (`CUDA_ARCH=sm_90`, default) or RTX 5090 32 GB (`CUDA_ARCH=sm_120`), CUDA Toolkit 13.0 or newer (13.2 tested), cuBLAS, a C++17 compiler, GNU Make, libcrypto.so.3, patch, curl and NumPy in addition to the CPU prerequisites. The first build fetches public dependencies. The repository includes the pinned Akita CUDA sources. See [reproduction](docs/reproduction.md) for the exact inputs and timing procedure.

```sh
./demo.sh prepare
./demo.sh cuda            # or: CUDA_ARCH=sm_120 ./demo.sh cuda on RTX 5090
./demo.sh checkpoint
./demo.sh prove work/weights.bin demo/history.json history.proof
```

At runtime, `author` inspects free GPU memory after loading the weights and persistent commitments: when less than 26 GiB remains free (e.g. on a 32 GiB RTX 5090), it automatically enables low-VRAM mode (`12 GiB` arena, `28.74 GiB` total VRAM); otherwise it uses a `25 GiB` arena (`41.74 GiB` total VRAM on H100). Override either choice with `Q4_LOW_VRAM=0|1` and `Q4_ARENA_GIB=<gib>`.

`prepare` builds the CPU tools and stages the patched CUDA sources and layouts. In a pre-staged distribution, use `./demo.sh build` instead. `checkpoint` downloads the pinned BF16 shards and tokenizer, verifies their digests and converts the weights. Reserve about 8 GiB for the converted weights in addition to the checkpoint. If you already have the files, replace that step with `python3 register.py /path/to/checkpoint work`. Use fresh proof output paths. For a paired proof use `./demo.sh prove-pair work/weights.bin demo/history.json paired.proof`.

The GPU checks the commitment to the converted weights at startup. To reproduce the registration independently on a host with sufficient memory, run

```sh
cat work/weights.bin work/constants.bin | target/release/roots work/device.reg
cmp work/device.reg demo/device.reg
```

Each square of 512 rows by 512 columns has the hidden coordinate fastest. O and Down are transposed. The tied matrix occupies the first 1485 tiles. Each of 36 layers adds 385 tiles in Q, K, V, O, Gate, Up, Down order. The padded source contains 2³² signed words. The registration binds a 16-byte domain, the source digest, 911356 bytes of integer constants including 54 signed Up corrections and one 256-byte root. The total is 911660 bytes.

## Measure a prepared transaction

Use the default target directory for these examples, or substitute your absolute `CARGO_TARGET_DIR`. The encode command prints live positions, response length and number of leaders. A process can reuse one prepared graph sequence for multiple requests with the same three numbers. Use different output paths on every call. The raw author emits evidence even when a response disagrees. Verify it separately.

```sh
target/release/reader encode demo/history.json work/a.ids
target/release/reader encode demo/space.json work/b.ids
(
    cd build/plan
    ./author ../../work/weights.bin ../../demo/device.reg 1024 1001 1 split \
        ../../work/a.ids ../../work/a0.proof ../../work/b.ids ../../work/b.proof \
        ../../work/a.ids ../../work/a1.proof ../../work/a.ids ../../work/a2.proof \
        ../../work/a.ids ../../work/a3.proof
)
./demo.sh verify demo/space.json work/b.proof demo/history.json work/a3.proof
```

Each replay covers the upload, complete inference, device Fiat-Shamir, proof reductions, native opening, mapped return and one stream wait. The host enqueues a fixed sequence. Model loading, graph capture, disk I/O, encoding and independent verification are excluded. Read the host elapsed milliseconds on the replay lines. On one H100 SXM 80 GB (700 W, CUDA 13.2), the last three history replays had medians 835.034 and 834.311 ms across two processes (1,199 and 1,200 TPS), with 2.52--2.57 s loading, 59--61 ms graph setup, 23.51 GiB peak live scratch inside a 25 GiB arena, and 41.74 GiB total device allocation delta. On one RTX 5090 32 GB (`CUDA_ARCH=sm_120`, CUDA 13.2), the last three history replays had medians 850.366 and 850.706 ms across two processes (1,177 TPS), with 3.11--3.21 s loading, 94--100 ms graph setup, 11.76 GiB peak live scratch inside a 12 GiB arena, and 28.74 GiB total device allocation delta. Both GPUs produce proofs matching the bundled `demo/*.proof` SHA-256 digests bit-for-bit. Short inputs still pay for the fixed geometry. The paired mode shares the signed prefix and issues two transcript continuations.

## Scope

The Q40 residual, per-head QKV scales, Q12 tied embedding and 4096-unit integer attention rule define the function being checked. In the eight fixed histories of O0354 the integer head path differed from a promoted checkpoint reference on 147 of 8184 top choices. That limited comparison gives no general guarantee about free generation.

Q4Head38 uses one projected product at the last fraction transition. The public challenges follow the two transmitted cross terms for each group. Its CUDA author computes the attention cross terms by directional scans, folds the first two trace messages from eight signed products per quartet and records whole-word overflows in the weighted histogram. For each final range layer the author uses nine weighted statistics from each aligned block of short values. It restores the first four-way fold from those values after the second draw. Its application and native kernels share the same canonical single-carry field addition and explicit carry chain for two wide products. The independent reader checks the same claims for every GPU schedule. Use this reader with Q4Head38 and Q4Pair38 only. For Q4Head37 packets use the reader from repository revision `4185ba01d`.

The author commits the trace, opens the model, trace and lookup table together and discloses 32 additional bit-column populations (128 bytes). The statement, fallback data and leaders are public. No zero-knowledge or whole-system security-bit claim is made for the clear `author` path. The 24-bit and 22-bit predicates price separate draws in the local analyses I0743 and I0744. The extraction assumptions, full reduction and adaptive transcript losses still require review. The paired reader checks both continuations. A capacity error, including excess unresolved candidates, unsupported integer ranges or exhaustion of a nonce search, fails the author.

## Statistical zero-knowledge mode (Whiteout over `Q64Ext2Profile`)

`src/zk/` and `src/bin/zk_author.rs` add a Whiteout statistical zero-knowledge layer over `Q64Ext2Profile` ($p = 2^{64} - 59$, $E = \mathbb{F}_{p^2}$, 169-bit ADPS16 Q-SVP) with `ZkWord` (`BalancedSignedDigit` 16-bit signed tables, ring dimension $D_A \le 1024$ for Q64 CRT headroom) and a unified masked opening across all three `[26, 30, 32]` groups (`lookup_hist`, `trace`, `model`). All four witness leaks in `lead::Advice` are replaced by masked zero-leak gadgets under 256-byte LHL-salted input/output token commitments $(C_{\mathrm{in}}, C_{\mathrm{out}})$:

1. `ones[32]` (`CNT` column populations) -> `eq`-weighted degree-3 Booleanity sumcheck.
2. `dirs` / `edits` / `jumps` -> private signed-edit and quadratic-jump sumchecks.
3. Plaintext input tokens -> 1,024-read embedding LogUp bound to $C_{\mathrm{in}}$.
4. Plaintext `screens` and output tokens -> private greedy shortlist rounding/tie-break check with 40-bit non-negative gap Booleanity plus teacher-forcing continuity sumcheck bound to $C_{\mathrm{out}}$.

Run the local end-to-end Whiteout test suite (compact `[12, 12, 12]` geometry, indistinguishability check, and 8 negative tamper checks) or build the full binaries:

```sh
./demo.sh zk-test
./demo.sh zk-build
CUDA_ARCH=sm_120 ./demo.sh cuda-zk   # builds device/zk_gpu.cu -> build/plan/zk_gen
```

Measured on 1x RTX 5090 32 GB (live 36-layer integer trace extraction via `zk_gen trace`) + 48-vCPU host (`zk_author prove-batch --vars 26,30,32 --cut 4 --d-res 256 --production-geom`; one-time setup `88.8 ms`, 8 GiB model read `3,476.9 ms`, one-time 4B model commit `874.1 ms`; $\nu_z = 21$, $\sigma = 23{,}027$, $\|z\|_\infty \le 213{,}515$, 1,127 pads, 25 operand pads):

| Workload (full `[26, 30, 32]`) | GPU trace | Whiteout ZK prove | Proof size | CPU verify | Sigma attempts |
|---|---:|---:|---:|---:|---:|
| `demo/history.json` (1,024 pos / 1,001 pred) | 169.6 ms | 2,691.6 ms | 94,237 B (92.0 KiB) | 13.5 ms | 1 |
| zkARc policy compilation (98 -> 27 tok) | 164.7 ms | 2,812.0 ms | 94,253 B (92.0 KiB) | 14.0 ms | 1 |
| zkARc action planning (52 -> 25 tok) | 164.3 ms | 2,703.7 ms | 94,222 B (92.0 KiB) | 15.2 ms | 1 |

*Current scope:* `zk_author` executes the full `[26, 30, 32]` Whiteout 3-group hiding commitment and masked Akita opening alongside all four zero-leak `Advice` gadgets over live 36-layer traces (with `emb_table` currently using a deterministic stand-in table); porting the 36-layer transformer `layer`/`lookup`/`range` sumchecks from the clear CUDA `author` (`917--930 ms` on RTX 5090) into symbolic `Sym` masking and CUDA-offloading the Whiteout masked prefix remain follow-up work.

## Rebuild the archive from a repository checkout

Packaging is optional. From a checkout, run these commands in this directory. The pre-staged distribution already contains the result of preparation.

```sh
./demo.sh prepare
python3 package.py
```

The packed file is `build/qwen3-4b.tar.gz`. Its top-level SHA256SUMS file lists the contents. The distribution keeps third-party sources with their existing notices. The pre-integration Q4Head34 control and the patches for runs through 112 use repository revision `b6d2e9112`. The experimental patches for runs 114 through 117 use the application at revision `4185ba01d`. The integrated Q4Head38 measurements use run 119.
