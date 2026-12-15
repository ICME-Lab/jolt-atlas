# Checking the Maverick product projections

[I0234](../../../../research/intents/I0234-compressed-registration.md) checks a compressed representation of the published GGUF source. [I0235](../../../../research/intents/I0235-integer-products.md) asks whether a single Akita opening on that source agrees with all 24 slots of the first held-out batch.

For each slot the verifier needs an independent registration pin, the ordered request set and 848 bytes of trusted trace information. The latter contain one pre-shift product claim and 52 local input evaluations at the column point. Each element is two little-endian 64-bit residues in the configured quadratic extension. The worker can produce these values for testing. A third party cannot use them as evidence of the trace without a separate argument. In particular, this test chooses the projection before inference. A proof with an adversarial trace needs an earlier checkpoint or a different order, as studied in [I0236](../../../../research/intents/I0236-layer-groups.md).

## Recreating the worker

Use [Akita b2a2506e](https://github.com/LayerZero-Labs/akita/tree/b2a2506e0f3b4f86321106d253c4a8521c434e99), [FlashProve 9e2bdd8f](https://github.com/anthropics/FlashProve/tree/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c), the first [held-out batch](../../omega/README.md), Rust 1.99.1, NumPy and PyTorch. Keep Python assertions enabled. Run from this directory. Set AKITA, FLASH, UNSEEN and WORK to absolute paths to the two checkouts, unseen.bin and a scratch directory. Set PRIOR to the unpacked [synthetic model worker](../model-opening/README.md#rebuild-the-device-experiment). Only its check.py, dense.py, model.akita and heights.bin are used. For a cross build set ZIG to the Zig 0.13.0 executable. For a native x86-64 Linux build omit it. Use a clang++ with NVPTX support, here LLVM 19.1.7.

```sh
here=$PWD
out=$here/../../results/maverick-products
mkdir -p "$WORK/worker"
python3 -B ../maverick-routes/pack.py "$FLASH" "$UNSEEN" "$WORK/routes"
python3 -B build.py "$AKITA" "$WORK/cpu"
clang++ --cuda-device-only -O3 -ffp-contract=off -std=c++17 -x cuda --cuda-gpu-arch=sm_90 \
  -S -nocudalib -nocudainc -Wall -Werror -I../single-root -I../model-opening products.cu -o "$WORK/model.ptx"
clang++ -O3 -ffp-contract=off -std=c++17 -x c++ -shared -fPIC \
  -I../single-root -I../model-opening products.cu -o "$WORK/quant.so"
PYTHONPATH="$FLASH/integrations/vllm/integer_model" python3 -B quant_check.py "$WORK/quant.so"
# Prepare the volume and place the returned ranges.txt under WORK first.
python3 -B package.py "$PRIOR" "$WORK/routes" "$WORK"
tar xJf "$WORK/bundle.tar" -C "$WORK/worker"
(cd "$WORK/worker" && shasum -a 256 -c inputs.sha256 && PYTHONPATH=. python3 -B "$here/layout_check.py")
```

The [volume instructions](../volume/README.md) describe the initial population. The [historical calibration](../../results/maverick-products/calibration/inputs.sha256) predates the volume, the pinned transfer buffers and the two extra registration files. Rebuilding PTX or the native executable with a different compiler or build path can change its bytes. Keep a separate manifest with each run. The unprivileged Linux worker needs one H100, enough memory for a compressed copy and its working space and the populated volume mounted at /workspace. With a 65,520 KiB stack run `python3 -Bu h100.py >driver.log 2>&1` from the extracted directory. Retain the small result files and log. The archive contains no model weights, access keys or device handles.

## How to interpret the stages

1. Twelve readers populate a single host copy from the volume. Each of five hashers checks one shard in order. An extent can be overwritten only after it entered the original SHA-256. Each tensor is permuted within its own original extent. The first conversion selects a shared exponent, quantizes to natural row order and checks the sorted digest of 434 canonical integer digests against the archived value. The token embedding participates here.
2. The paired transfer control compares direct copies and two page-locked windows on six polynomials in both orders. Registration covers the other 433 tensors and their padding. It reconstructs W13 blocks from compressed bytes in 1,069 contiguous runs and uses the [exact transform](../model-opening/README.md). Eight complete blocks also go to the CPU to check selected commitment coefficients. The pin binds the source identity, catalog, layout and registered outer coefficients. The registration must be trusted independently. With a locally pinned reuse.json the CPU rechecks the saved inputs to registration and the pin instead of requesting another transform scan.
3. Inference reconstructs natural matrices one layer at a time. It checks the 24 input digests, all range tests, every routed selection and all 24 predictions. The product hook accumulates unshifted output projections and separately projects each input. Queries and keys enter before rotary mixing. Routed and shared down outputs get the same tags before the single shift.
4. The model reduction independently regenerates 373 weight projections, checks 24 output claims, takes 20 shared quadratic steps and retains the Akita partials at step eight. Direct contractions of the original input vectors check all 1,248 local reads. The ordinary Akita prover requests a separate sparse response on fresh challenges. Each attempt reloads the 433 compressed sources. The public packet contains the local rounds, peer digests, 373 model evaluations and the opening proof.
5. The online interval starts after registration, before the first inference allocation, and ends on receipt of the proof. Separate the boundary audits, independent checks and public verification that follow it. PyTorch allocator peaks omit driver-only allocations. The 50 ms cgroup samples include shared source pages. Process RSS can include the same pages in multiple processes.

The [two-layer control](synthetic.py) uses generated small integers with repeated expert weights. It exercises graph replay and activation capture on slot zero and cannot validate public model conversion or claim a speedup.

## Calibration replay

From this directory run `python3 -B audit.py ../../results/maverick-products calibration` with NumPy. It compares the recorded checksums, exponent selections, bit lengths and shapes to the earlier replay and pinned layout. It does not download weights. The [original worker manifest](../../results/maverick-products/calibration/inputs.sha256) belongs to the calibration measured in [O0086](../../../../research/observations/O0086-compressed-source.md).

## Reusing a previous registration

Use the [same volume](../volume/README.md) and include its previously accepted external reuse.json and ranges.txt under WORK. The loader checks the complete public source and the checksum of the earlier calibration. It rearranges each compressed tensor through one CPU scratch area. It inherits the previous exponents and does not measure new integer tensor hashes in this mode. The generated restore.csv and source-audit.json distinguish this path. The GPU still regenerates all matrices required for inference and the two model passes. The CPU checks its setup key, the saved registration inputs and the pin. The original proof, folded response and trace are never used as worker inputs.

With PYTHONPATH pointing to an unpacked worker and its files in the working directory, run `python3 -B /absolute/path/to/maverick-products/restore_check.py` for the independent offset test. One four-byte position replaces each 1,024-column compressed unit. For the full run use `python3 -B audit.py ../../results/maverick-products RUN` from the source directory, where RUN is the name of the returned result directory in maverick-products. Keep the external calibration directory alongside it.

## Archived real opening

[O0089](../../../../research/observations/O0089-maverick-products.md) describes the scope. The first run used the controller inputs in [h100/inputs.sha256](../../results/maverick-products/h100/inputs.sha256). Later packages also support restore.py. Reproduce the host audit and single-client check from this directory with OPENING set to the absolute path of the native CPU verifier and TARGET set to an empty temporary directory.

```sh
set -eu
pub=../../results/maverick-products/h100
pin=37891bd32838bb113b00f02de067a51e9159991d2fe6e67b130e15daa3e885c5
python3 -B audit.py ../../results/maverick-products h100
python3 -B boundary.py audit "$pub" "$pin" "$TARGET"
RUST_MIN_STACK=67108864 python3 -B boundary.py "$OPENING" ../../results/single-root "$pub/registered.bin" "$pin" 23 "$TARGET/packet.bin" "$TARGET/expected.bin"
python3 -B ../trace-inputs/defer.py "$pub"
```

The audit constructs the packet from the entire run for testing. The last verifier call needs only the isolated files, fixed model material and public context. The audit copies expected.bin from the prover to exercise the interface. An independent trace proof would need to authenticate its contents.

[O0090](../../../../research/observations/O0090-restart.md) reports the second worker. Use the same commands with restart in place of h100 for its saved files. Compare the two returned directories with `python3 -B compare.py ../../results/maverick-products`. The two runs have the same independent registration pin.
