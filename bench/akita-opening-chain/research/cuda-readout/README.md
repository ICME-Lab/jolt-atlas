# I0566 — an identical packet on the H100

Use [I0565](../vocabulary-proof/README.md) with the same model, public records, catalog, registration, expected receipts and original reader executable. Build on Apple silicon with LLVM clang++ including NVPTX, llvm-ar, llvm-strip, Rust 1.99.1 with x86_64-unknown-linux-gnu and a Zig 0.13 linker. Use absolute paths, an existing clean target directory and a scratch directory. Run from here.

```sh
set -eu
d=$WORK/cuda-readout
v=$WORK/vocabulary-proof
ref=$PWD/../../results/vocabulary-proof
out=$PWD/../../results/cuda-readout
export ZIG CARGO_TARGET_DIR
mkdir -p "$d" "$out"
bash build.sh "$AKITA" "$d/build"
python3 -Bu pack.py "$v" "$ref" "$d" seed
```

[host.cpp](host.cpp) checks the field arithmetic, signed extremes and all four padded address grids before compiling [bulk.cu](bulk.cu) as SM90 PTX. [patch.py](patch.py) generates a scratch variant of the original readout. [gpu.rs](gpu.rs) loads the CUDA driver and cuBLAS dynamically. Use one proof per process. Confirm the scalar representation before copying native arrays. The same original reader needs no CUDA context. The pinned weight and integer direction bounds ensure that every input operand and the sum of absolute products are representable using binary32. The complete proof digests supply a separate check.

Use the [guarded lifecycle](../volume/README.md) and the confirmed 300 GB mount in US-CA-2. Keep the entire existing Maverick tree. Use a separate non-root writable directory /workspace/akita-qwen3-v1 for the expected hash-named i16 embedding only. On subsequent runs use reuse in place of seed. Verify the archive digest against the controller and its per-file manifest. Extract into an isolated local worker directory, owned by the non-root process. Run python3 -Bu h100.py there. An official PyTorch 3.1.0 CUDA 13.2 image, a single H100 and four Rayon threads were used. Retrieve results and stop on collection. Keep the independent idle monitor active. Use a private external directory for returned packets. Only the compact measured data go into the research results.

```sh
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864 OPENBLAS_NUM_THREADS=1
python3 -B verify.py "$v" "$RETURNED/results" "$ref" "$ORIGINAL_READER" "$out"
```

The three rotations vary start and direction. They include every method per item. No observations are removed. A separate event-instrumented pass uses the long request only. All original counts, wire and full packet digests must match. The [worker](h100.py) checks the independent reader and the public policy every time. [verify.py](verify.py) checks the returned 151-target dyadic packet on the original build and rechecks every recorded identity and count.

Warm time follows the same boundaries as [the Mac control](../vocabulary-proof/README.md). Model includes device setup, the two static weight arrays, a 16-row warm-up, and the cold CPU commitment. Per-request transfers, cuBLAS and kernel ordering, host conversions, synchronizations and CPU tails are in the warm path. Product layers of fewer than 8192 extension elements are evaluated on the host. The launch count includes one call per cuBLAS projection. GPU memory counts explicit live driver allocations, excluding context, JIT and library workspace. H2D and D2H are per-request byte counts. Resident and static transfers are separate. Event intervals include each kernel or cuBLAS call, without the intervening copies or CPU work. Process wall includes initialization, teardown, file work and cold setup. Reader excludes the subsequent numerical policy interval. The summary uses medians except for the stated range and memory maxima. Application subtracts the native opening within each trial before aggregation. See [O0267](../../../../research/observations/O0267-cuda-readout.md).

[grid.cpp](grid.cpp) checks the optional common-coefficient grid through four axes against ordinary field folds. This is a separate arithmetic control with no timed GPU claim.

```sh
clang++ -O2 -std=c++17 -Wall -Werror -I../../../../cuda/qwen/build/akita-grouped grid.cpp -o "$d/check-grid"
"$d/check-grid"
```
