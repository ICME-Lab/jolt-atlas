# A conditional Maverick opening from the normalized low terminal

[I0246](../../../../research/intents/I0246-shift-opening.md) takes a weighted lookup denominator D, correction C and head H per client. These values use a diagnostic point fixed before inference. C−D+H gives one scalar for the shared model product. The first pass separately accumulates unrotated and ordinary products. A quadratic sumcheck folds seven low row bits and ten time bits. The second pass regenerates all local input projections with the new point, preserving the old three high row bits. One column reduction leads to an Akita opening under the original registration.

The trusted boundary is 55 extension elements, 880 bytes, per request. It includes D, C, H and 52 local terminal reads. This experiment leaves the occurrence proof, its multiplicities, the authentication of those reads, the nonlinear operations, embedding and prediction checks open. The actual checks of tokens, routes and the integer computation are controls for an honest replay. A portable proof of the integer trace would have to bind it before deriving diagnostic challenges. No security claim for the full noninteractive composition follows from this measurement.

## Reproduction

Start with the [unpacked worker](../maverick-products/README.md#reusing-a-previous-registration) containing the externally accepted reuse.json, the checked range layout and no proof or trace. Point PRIOR at that directory. Use absolute paths, a fresh WORK, clang++ with NVPTX and Python with PyTorch and NumPy. Keep assertions enabled. From this directory run the following commands.

```sh
set -eu
here=$PWD
mkdir -p "$WORK/send"
clang++ --cuda-device-only -O3 -ffp-contract=off -std=c++17 -x cuda --cuda-gpu-arch=sm_90 \
  -S -nocudalib -nocudainc -Wall -Werror -I../single-root -I../model-opening shift.cu -o "$WORK/model.ptx"
clang++ -O3 -ffp-contract=off -std=c++17 -x c++ -shared -fPIC \
  -I../single-root -I../model-opening shift.cu -o "$WORK/host.so"
python3 -B package.py "$PRIOR" "$WORK"
tar xJf "$WORK/bundle.tar" -C "$WORK/send"
(cd "$WORK/send" && shasum -a 256 -c inputs.sha256 && PYTHONPATH=. python3 -B "$here/control.py" "$WORK/host.so")
```

Use the [existing volume and expense checks](../volume/README.md) with a single H100. Follow the worker instructions in [maverick-products](../maverick-products/README.md#recreating-the-worker). Use the new archive for this invocation. The [original failure](../../results/shift-opening/inference-stop/driver.log) occurred after inference when writing the public planes. The host control now allocates the tensor under PyTorch inference mode.

## Isolated verifier

Each packet begins with a four-byte little-endian proof length. At the three starting values and again at the derived column anchor it carries only the ordered sibling hashes. For each of 17 prefix and 20 column rounds it carries two 16-byte samples and a path. Derive g(1) from the incoming scalar and g(0). Bind the two transmitted samples in the first reduction and the reconstructed triple in the column reduction. Append the 373 model evaluations and the proof. The [binary tree](https://www.rfc-editor.org/rfc/rfc9162.html#section-2.1.3) has five siblings for each of the first sixteen slots and four for each of the last eight. It authenticates transcript positions. Akita provides the polynomial commitment. The final session binds both reductions, the public multipliers and the request context.

Set OPENING to the native [Rust verifier](../model-opening/README.md) and TARGET to an empty temporary directory. The audit creates expected values from the captured witness to exercise the verifier. In actual use they must come from an independent local argument. Each final command checks just one packet and its own boundary with fixed public material.

```sh
set -eu
export RUST_MIN_STACK=67108864 RAYON_NUM_THREADS=3
ulimit -s 65520
pub=../../results/shift-opening/h100
pin=37891bd32838bb113b00f02de067a51e9159991d2fe6e67b130e15daa3e885c5
python3 -B verify.py audit "$pub" "$pin" "$TARGET"
for s in 0 23; do
  python3 -B verify.py "$OPENING" ../../results/single-root "$pub/registered.bin" "$pin" \
    "$s" "$TARGET/packet-$s.bin" "$TARGET/expected-$s.bin"
done
```
