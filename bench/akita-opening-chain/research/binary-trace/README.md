# Binary counts inside each trace commitment

[I0256](../../../../research/intents/I0256-binary-trace.md) replaces 48 public low-word histograms in the [overlapping replay](../overlap-trace/README.md). The extra table argument uses the two poles of each existing comparison. The new catalog has 200 polynomials of 24 variables, four blocks per polynomial and one W16 digit. The [source bounds](../../../../research/Akita/BinaryTrace.lean) cover the extra blocks. This is an experiment with a conditional trace statement. Range, nonlinear arithmetic, states and the prediction still require additional checks.

## Order

1. Form each slot's low words and histogram from the captured layer before committing. Write digit j of count i at signed plane 129 + floor(j/8), feature i mod 1,024, time floor(i/1,024) + 128 (j mod 8). There are 133 planes per slot. Commit the sources and derive both comparison poles from the pinned transcript with the old digest field fixed to zero. Retain the actual digest for comparison in the experiment archive only.
2. Regenerate all low words in the original batches of eight. Check equality of the entire histogram, the active mass and both occurrence products. Retain the final slot state, poles and occurrence roots. Keep the local high and early projection calculations.
3. [Build a table tree](counts.cu) independently from the four digit planes of each slot. A zero bit contributes one. A true bit contributes z minus its index. Compute both weighted products and require the two occurrence roots. A bit-conditioned shortcut in the honest builder requires the independent bitness argument in verification.
4. [Join the 64 roots](walk.py) after the occurrence transcript. The first five bits select a digit, the sixth a pole. Append one index bit per level with the low index bit first. Keep the pole coordinate throughout. Use the two compressed coefficients of each degree-two polynomial and a final pair at every level. The resulting 23 coordinates have five digit bits, one pole bit and seventeen index bits. Store the 64 roots and the subsequent messages in tables.bin, ordered by layer and slot.
5. [Bind the leaf](binary.py) and the slot's completed history in its first trace message. Mix the linear read, active mass and bitness with the other trace constraints. Extend index times equality pointwise. The final public coefficients use moments on the ten low and seven high index bits. Mass uses its high digit weight at each plane and its low digit weight in the top three time bits. Bitness uses fresh feature and time coordinates with four independent coefficients. The original degree bounds apply to the extended check. Include 140 reads and 200 terminal values in the same trace PCS path.

## Reproduce

Use the pinned tools, H100 and network source of [the serial run](../live-trace/README.md#build). From this directory set AKITA to the same crate checkout, WORK to a clean absolute path, LINKER to the GNU-compatible Zig executable and PRIOR to the validated extracted [overlap archive](../overlap-trace/README.md).

```sh
set -eu
here=$PWD
mkdir -p "$WORK/send"
ulimit -s 65520
export RAYON_NUM_THREADS=2 RUST_MIN_STACK=67108864
bash build.sh "$AKITA" "$WORK/local"
python3 -B "$WORK/local/sparse.py" "$WORK/local/pool" "$WORK/local"
ZIG="$LINKER" bash build.sh "$AKITA" "$WORK/linux"
python3 -B kernel.py "$WORK/trace.cu"
clang++ --cuda-device-only -O3 -ffp-contract=off -std=c++17 -x cuda --cuda-gpu-arch=sm_90 \
  -S -nocudalib -nocudainc -Wall -Werror -I. -I../single-root -I../model-opening "$WORK/trace.cu" -o "$WORK/model.ptx"
clang++ -O3 -ffp-contract=off -std=c++17 -x c++ -shared -fPIC -I. -I../single-root -I../model-opening \
  "$WORK/trace.cu" -o "$WORK/host.so"
python3 -B package.py "$PRIOR" "$WORK"
tar xJf "$WORK/bundle.tar" -C "$WORK/send"
sed 's/np.zeros(129,/np.zeros(133,/g' ../live-trace/control.py > "$WORK/send-control.py"
(cd "$WORK/send" && shasum -a 256 -c inputs.sha256 && PYTHONPATH=. python3 -B "$WORK/send-control.py" "$WORK/host.so")
(cd "$WORK/send" && PYTHONPATH=. python3 -B "$here/control.py")
```

Run the complete worker under the [same guard](../volume/README.md#automatic-idle-detection). Keep all results off the network volume. The new commitments are challenge-dependent and belong to one run.

## Verification

The [reader build](reader.py) depends only on local source. Compare the generated queries.py with the worker manifest. Set OPENING to the model CPU verifier and TARGET to a fresh destination.

```sh
set -eu
ulimit -s 65520
export RAYON_NUM_THREADS=3 RUST_MIN_STACK=67108864 PYTHONPATH="$PWD/../early-inputs"
root=../../results/binary-trace
pub="$root/all/h100"
pin=37891bd32838bb113b00f02de067a51e9159991d2fe6e67b130e15daa3e885c5
python3 -B reader.py "$WORK/cpu"
python3 -B "$WORK/cpu/read.py" audit all "$pub" "$pin" "$WORK/local/pool" "$root" "$TARGET"
for s in 0 23; do
  python3 -B "$WORK/cpu/read.py" client all "$OPENING" "$WORK/local/pool" "$root" \
    ../../results/single-root "$pub/registered.bin" "$pin" "$s" "$TARGET"
done
```

The auditor compares every original histogram digest, both roots of each comparison, and two retained histograms directly. The recipient reads no histogram, digest or separate product roots. It derives the two roots from the transmitted plane roots. Each slot receives 1,024 bytes of roots and 8,160 bytes of descent messages per layer. The trace messages and paths, excluding the PCS proof, cost 13,988 or 12,836 bytes per layer. The 5,216 side bytes include 48 high corrections, 276 early inputs and the remaining two trusted head values. The audit performs separate tests for a mass-preserving balanced root change and for omission or alteration of transcript data. This compact encoding does not guarantee privacy.
