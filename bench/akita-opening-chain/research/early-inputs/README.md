# Early inputs for a common Akita opening

[I0253](../../../../research/intents/I0253-early-inputs.md) asks when a client can finish its trace-input queries. Keep the [occurrence products](../low-products/README.md), shifted output reductions and common model layout from [I0252](../reunite/README.md). Evaluate every input type while its layer is resident. This exposes the values required by a future trace proof. They are still assumed correct.

## Two projections in one layer

Each slot first checks the paired products and seven row rounds as before. Retain the raw row totals for this layer. Mix the 24 histories with the same binary tree as the common reduction. Sample ten row and four role coordinates, common across slots in the layer. Contract each signed matrix along its rows. In the head the 198 output pieces use the coefficients of the head claim. For the routed and shared down projections, keep two inputs and one output.

The [device code](early.cu) interleaves the routed coordinates as ten low feature bits, seven expert bits and then the remaining feature bits. Ordinary queries use the low feature bits and direct high bits. A dense layer takes 14 column rounds, a routed layer 20 and the head 13. In each case pad shorter inputs with zeros. The 49 groups add 1,515 rounds including the row and role rounds. The two time vectors distinguish Q and K on rotated layers. Ordinary Q and K instead use the V input times 4,096. Read each input family once at the resulting relative point.

Contract each matrix a second time along its columns. For each layer and slot, use [these coefficients](early.py) and its own input scalars to form 22 vectors of 1,024 rows. The ordinary group, sixteen routed roles and five down roles use the same organization as before. From now on the original layer inputs and weights are dispensable. Bind the terminal, input evaluations and history before the fresh 49-term mixture.

After the head, use 14 common rounds and one 20-round column proof with the existing model registration. [The worker](inside.py) materializes the 52 inputs at this stage. In contrast, the verifier forms each final evaluation by overlapping the ten feature bases once per layer and summing the high coefficients in the actual physical layout. Verify all 373 weight readings with one Akita opening. The [formal identities](../../../../research/Akita/EarlyInput.lean) assume valid local polynomials and authenticated endpoints.

## Isolated data

The packet adds one initial path and 14 plus the chosen number of column messages with paths in each of 49 groups. Place each group after its seven row messages and before the next layer. The head group precedes the common mixture. A message contains two canonical 16-byte field elements. The per-slot path is 160 or 128 bytes.

The side file contains 48 records of 80 bytes for the histogram digest, two roots and the high correction. The final 4,448 bytes hold the head and 277 early scalars in layer order. They correspond to the attention input, attention output projection input, normalized feed-forward input and shared down input, followed where present by the rotary input and the two selected inputs. The head has one input. With all 48 public histograms, 5,216 bytes remain trusted. In the archive, retain one public histogram each for slots 0 and 23, using recorded digest and root boundaries elsewhere. All histograms were tested inside the live worker. The low transcript link reuses the exact bytes from the previous run.

## Reproduce

Use [the preceding worker](../reunite/README.md#reproduce) unpacked in PRIOR, with its pinned manifest intact. Build from this directory with absolute paths and a clean WORK directory. Use Clang 19 and a Python environment with NumPy and PyTorch.

```sh
set -eu
here=$PWD
mkdir -p "$WORK/send"
clang++ --cuda-device-only -O3 -ffp-contract=off -std=c++17 -x cuda --cuda-gpu-arch=sm_90 \
  -S -nocudalib -nocudainc -Wall -Werror -I../single-root -I../model-opening early.cu -o "$WORK/model.ptx"
clang++ -O3 -ffp-contract=off -std=c++17 -x c++ -shared -fPIC \
  -I../single-root -I../model-opening early.cu -o "$WORK/host.so"
python3 -B package.py "$PRIOR" "$WORK"
tar xJf "$WORK/bundle.tar" -C "$WORK/send"
(cd "$WORK/send" && shasum -a 256 -c inputs.sha256 && PYTHONPATH=. python3 -B "$here/control.py" "$WORK/host.so")
```

Use the [bounded lifecycle](../volume/README.md#automatic-idle-detection) and [device instructions](../maverick-products/README.md#recreating-the-worker). A run appends records and requires a fresh results directory. Check the externally pinned registration. The original occurrence archive must match byte for byte. For CPU checks use the independent Akita verifier as OPENING and an empty directory TARGET. The audit reconstructs each packet from the controlled archive. The last two invocations use one client's files and one public histogram at a time.

```sh
set -eu
export RUST_MIN_STACK=67108864 RAYON_NUM_THREADS=3
ulimit -s 65520
pub=../../results/early-inputs/h100
pin=37891bd32838bb113b00f02de067a51e9159991d2fe6e67b130e15daa3e885c5
python3 -B verify.py audit "$pub" "$pin" "$TARGET"
for s in 0 23; do
  l=$((s / 23))
  python3 -B verify.py "$OPENING" ../../results/single-root "$pub/registered.bin" "$pin" "$s" \
    "$TARGET/packet-$s.bin" "$TARGET/expected-$s.bin" "$l" "$pub/counts-$l-$s.bin"
done
```
