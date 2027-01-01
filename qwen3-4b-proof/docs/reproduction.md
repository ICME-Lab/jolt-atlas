# Build, verify and reproduce Run 122

## CPU verification

Install Rust 1.99.1 via rustup, Python 3.11 or later, Bash, curl, tar and a host C toolchain. Start in `qwen3-4b-proof`. A checkout needs the locked dependencies on the first build. The packaged distribution supports offline verification without CUDA or weights.

The commands check the package, verify both formats for the mathematics prompt and print a report for `sum`, a short question asking for 19 + 23.

```sh
./demo.sh check
./demo.sh verify demo/history.json demo/history.proof
./demo.sh verify-pair demo/history.json demo/history-pair.proof
./demo.sh report demo/sum.json demo/sum.proof
```

The [offline check][offline] accepted all five examples and rejected three substitutions. The [application tests][reader] rejected all 66 modified packets and the [native tests][native] rejected all 11. The boundary cases included a mismatch at the last token (index 1,000) and an early stop after 11 matching predictions. These are recorded results.

## GPU setup and proving

Use Linux, an H100 80 GB (`CUDA_ARCH=sm_90`, default) or RTX 5090 32 GB (`CUDA_ARCH=sm_120`), CUDA Toolkit 13.0 or newer (13.2 tested) with cuBLAS, a C++17 compiler, GNU Make, patch, libcrypto.so.3 and NumPy. From the repository root, enter `qwen3-4b-proof`. Run the following with fresh output paths.

If your SSH shell cannot find `nvcc` and CUDA is installed under `/usr/local/cuda`, run `export PATH="/usr/local/cuda/bin:$PATH"` first.

```sh
./demo.sh prepare
./demo.sh cuda            # or: CUDA_ARCH=sm_120 ./demo.sh cuda on RTX 5090
./demo.sh checkpoint
./demo.sh prove work/weights.bin demo/history.json history.proof
```

1. `prepare` builds the Rust tools and generates the device plans. It copies the [in-tree sources](../../qwen3-proof/device/akita-cuda) into the build directory and applies the shared and 4B patches. A pre-staged archive uses `./demo.sh build` instead.
2. `cuda` compiles the library and prover for `CUDA_ARCH` (defaults to `sm_90`; pass `CUDA_ARCH=sm_120` on RTX 5090).
3. `checkpoint` downloads three BF16 shards and `tokenizer.json` from the [pinned checkpoint][checkpoint] into `work/checkpoint`. Conversion checks all four digests and needs 8 GiB beyond the checkpoint. Existing files are reused. If a digest fails, move the affected file out of the cache and retry. For an existing local checkpoint, run `python3 register.py /path/to/checkpoint work` instead.
4. `prove` runs inference, writes the new proof and verifies it on the CPU. Expect `1001/1001 matches boundary=true generated=true`. To try the paired format run `./demo.sh prove-pair work/weights.bin demo/history.json paired.proof`. On GPUs with less than 26 GiB free after loading weights (such as a 32 GiB RTX 5090), low-VRAM mode (`12 GiB` arena, `28.74 GiB` total VRAM) activates automatically; override with `Q4_LOW_VRAM=0|1` and `Q4_ARENA_GIB=<gib>`.

On a host with enough memory, independently recompute the registration and compare it with the bundled copy.

```sh
cat work/weights.bin work/constants.bin | target/release/roots work/device.reg
cmp work/device.reg demo/device.reg
```

## Independent H100 reproduction

The [replay log](h100-reproduction.log) comes from a clean export of just `qwen3-proof` and `qwen3-4b-proof` at `bce2b08cc` on a RunPod H100 80 GB. Both newly generated proofs matched the bundled `history` and `space` SHA-256 digests. Two fresh processes measured median warm history times of 875.31 ms (1,143.59 TPS) and 876.47 ms (1,142.08 TPS). CPU verification of the last history proof in each process took 40.80 ms and 38.86 ms after registration. This host did not reproduce the 19.19 ms CPU result from Run 122.

## Timed replay

Use the default target directory. Set `RAYON_NUM_THREADS=3` for verification. Here `a.ids` is history and `b.ids` is space. The arguments `1024 1001 1` specify the number of input positions, response tokens and leading candidates per prediction. Reuse the graph only when all three match. The GPU executable `author` can return evidence of a mismatch, so run the final verification command too.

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

Divide 1,001,000 by the median host time in milliseconds of the final three history replays. Repeat in a fresh process with new output paths. To check the mathematical library, run `lake build` in `research` with Lean 4.29.1.

[offline]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/bench/akita-opening-chain/results/qwen3-4b/run122/offline.log
[reader]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/bench/akita-opening-chain/results/qwen3-4b/run122/reader.log
[native]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/bench/akita-opening-chain/results/qwen3-4b/run122/native.log
[checkpoint]: https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554
