# I0567 — two native batch operations at the original opening

Start from the exact [I0565 data and unaccelerated Mac reader](../vocabulary-proof/README.md) and the [I0566 CUDA setup](../cuda-readout/README.md). Use absolute paths, separate scratch builds and four Rayon threads. Keep the catalog, model pin, CPU backend and all recursive work unchanged. Run from here with the same toolchain, libraries, Zig linker and CUDA-capable LLVM as I0566.

```sh
set -eu
d=$WORK/split-opening
v=$WORK/vocabulary-proof
ref=$PWD/../../results/vocabulary-proof
out=$PWD/../../results/split-opening
export RUST_MIN_STACK=67108864 RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export ZIG
mkdir -p "$d" "$out"
CARGO_TARGET_DIR=$MAC_TARGET bash build.sh "$AKITA" "$d/mac" mac
(cd "$v" && AKITA_ROOT=3 "$d/mac/readout" prove "$(cat catpin)" "$(cut -d, -f1 registered)" 1 996 && shasum -a 256 packet)
CARGO_TARGET_DIR=$LINUX_TARGET bash build.sh "$AKITA" "$d/build" cuda
python3 -Bu pack.py "$v" "$ref" "$d" reuse
```

The [generator](adapt.py) applies the shared point and root changes to a scratch build only. Use a fresh process per proof. [root.rs](root.rs) checks each native profile and request. Setting 0 uses the two original CPU batch methods. Setting 1 retains the two row halves for packing, with the stock sparse response. Setting 2 also computes the sparse response in [split.cu](split.cu). Setting 3 compares both arrays element by element against their originals within one author. The local check uses [native.cpp](native.cpp) in place of the device code.

Run the generated worker as in I0566 on a single guarded H100 with the already staged hash-pinned W on the retained volume. Rotate settings on the short and long direct and dyadic cases, use setting 2 for every method and size, and run both setting 3 checks outside the main trials. Stop on collection. Use the same independent guard for deletion after twenty minutes idle. Check the returned executable, PTX and manifest hashes against the launch bundle.

```sh
python3 -B verify.py "$v" "$RETURNED/results" "$ref" "$ORIGINAL_READER" "$out"
```

[verify.py](verify.py) uses the original control receipts and a separate unaccelerated reader, including the policy replay. Each setting must preserve the entire serialized packet. Timing and allocation definitions follow I0566. The row interval includes computing and retaining the halves. The sparse interval includes the actual signed offset expansion, device calls, copies back and native response construction. Packing and sparse times sum all calls for that proof. The remaining opening time subtracts both measured intervals within each trial. Paired speedup takes the median of the three per-rotation ratios to the original. See [O0269](../../../../research/observations/O0269-split-opening.md) and [the arithmetic assumptions](../../../../research/intents/I0567-split-opening.md).
