# Live trace openings at Maverick dimensions

[I0254](../../../../research/intents/I0254-packed-trace.md) tests the local projection equations of [the early-input replay](../early-inputs/README.md) against an actual signed source committed with Akita. The model registration and the fixed 24 requests are unchanged. Each selected layer has one new commitment and proof for all 24 clients. For the three-layer control choose layers 0, 1 and 3 using zero-based indices. For the full control choose all 48 layers. The final head is separate.

## Source order

Use the [routed W16 geometry](../packed-trace/README.md) for both layer types. Within a slot the plane order is below. Store features in the ten low bits and time in the next ten. Store the four low bits of the global plane number in the top four bits of each polynomial address. The polynomial index is the global plane number divided by 16. Each slot advances the global plane number by 129. The last polynomial has eight spare planes. All unused planes are zero in the honest producer.

| Offset | Planes | Per 1,024 features |
|---|---:|---|
| 0 | 12 | Two limbs per aligned Q and K |
| 12 | 1 | Wide V |
| 13 | 15 | Three limbs per first residual increment |
| 28 | 32 | Two limbs per wide gate plus 128 |
| 60 | 16 | Wide up value |
| 76 | 15 | Three limbs per second residual increment |
| 91 | 15 | Attention input, output projection input and ordinary FFN input |
| 106 | 16 | SiLU, including values where the up factor vanishes |
| 122 | 2 | Router, restricted to rows below 128, with seven address bits at 128 through 134 of the first plane |
| 124 | 5 | Selected FFN input |

The most significant word uses an arithmetic shift. Each earlier word takes a residue modulo 65,536 and subtracts 32,768. Decode into the extension with the constant restored. The router's public row vector is masked before extension. Thus even a nonzero decoded value beyond its 128 live rows contributes zero to the Boolean sum. For the seven selected address rows use the stored low words directly. The live capture compares the product of every SiLU and up pair to the corresponding 64-bit shared or routed down input.

## What is proved

[The worker](live.py) commits after the local inference and before the low-product poles. Bind the selected layers, model, request order, schedule, layer and commitment to those poles. The low proof and first seven rounds stay slot-specific. The early column proof uses all 24 histories and fixes the local inputs. Draw independent coefficients after binding them and the high correction. Remove the public constant for both live and dummy sites. Run ten cubic rounds on the feature axis and ten degree-ten rounds on time. Include the selected address polynomial in the time pass. The public time projection on rotary layers incorporates the adjacent sine term with its transposed sign.

[The verifier](queries.py) reconstructs this terminal using the 129 plane evaluations at the common feature and time point and seven additional reads of the first router plane. The dense case uses the same framing. Bind all these claims before combining them. Contracting time on the signed source leaves 1,024 entries per plane. For each client, sum the equality weights for every requested address in every physical polynomial. Fourteen quadratic rounds handle features and the four high plane bits. The 194 physical evaluations are shared. The Akita point puts the new ten feature coordinates first, then the ten time coordinates and the last four address coordinates.

[The kernels](trace.cu) also contract the two modulus transforms, signed response and packed partials at the required coordinates. This uses the external operation interfaces of the pinned PCS. Each response widens signed coefficients before negation. The [integer bounds](../../../../research/Akita/TraceOpening.lean) and [interactive identities](../../../../research/Akita/PackedTrace.lean) require the stated hypotheses. This does not prove the integer semantics of the committed trace. In particular the public histogram boundaries, correct clamp and nonlinear operations, links between layers and the final prediction have separate obligations. No privacy or whole-protocol Fiat–Shamir result follows from this experiment.

## Build

Use absolute paths and a clean WORK directory. Set AKITA to the unmodified checkout pinned in [the model opening](../model-opening/README.md). Set PRIOR to the extracted early-input archive, including its exact manifest. Use Python with NumPy, Rust 1.99.1 with rustfmt, Clang 19 and the same Linux GNU linking tools as in that model opening. Invoke from here. Set LINKER to the absolute path to the Zig executable.

```sh
set -eu
here=$PWD
mkdir -p "$WORK/send"
ulimit -s 65520
export RAYON_NUM_THREADS=2 RUST_MIN_STACK=67108864
bash build.sh "$AKITA" "$WORK/local"
python3 -B sparse.py "$WORK/local/pool" "$WORK/local"
ZIG="$LINKER" bash build.sh "$AKITA" "$WORK/linux"
clang++ --cuda-device-only -O3 -ffp-contract=off -std=c++17 -x cuda --cuda-gpu-arch=sm_90 \
  -S -nocudalib -nocudainc -Wall -Werror -I../single-root -I../model-opening trace.cu -o "$WORK/model.ptx"
clang++ -O3 -ffp-contract=off -std=c++17 -x c++ -shared -fPIC \
  -I../single-root -I../model-opening trace.cu -o "$WORK/host.so"
python3 -B package.py "$PRIOR" "$WORK" "$PROFILE"
tar xJf "$WORK/bundle.tar" -C "$WORK/send"
(cd "$WORK/send" && shasum -a 256 -c inputs.sha256 && PYTHONPATH=. python3 -B "$here/control.py" "$WORK/host.so")
```

Set PROFILE to three or all. Use the [bounded lifecycle](../volume/README.md#automatic-idle-detection) and the same [device conditions](../maverick-products/README.md#recreating-the-worker). Use an empty results directory and the non-root worker. Keep the authenticated source and registration on the network volume. Proof transcripts are run-specific. The worker verifies the shared model statement and independent projections. Verify the new trace proofs from the returned files with the CPU auditor.

## Wire and verification

Each selected layer adds a 4-byte little-endian proof length, its 256-byte commitment, the initial path, 20 messages and their paths, 136 extension elements and a path, 14 quadratic messages and their paths, 194 extension elements and the Akita proof. Each sumcheck message omits the value at one. The archive holds all full messages in slot order and a single shared proof. The client only consumes its own messages, authentication paths and the shared parts. The layers and catalog are pinned by the application. Without all public histograms, verification uses independently fixed count digests and roots. The two archived public examples cover different path lengths and layer types.

Use OPENING for the independent model checker, TARGET for a fresh directory, and WORK for the trace checker build. The client commands require no peer files.

```sh
set -eu
export RUST_MIN_STACK=67108864 RAYON_NUM_THREADS=3
ulimit -s 65520
root=../../results/live-trace
pub="$root/$PROFILE/h100"
pin=37891bd32838bb113b00f02de067a51e9159991d2fe6e67b130e15daa3e885c5
python3 -B verify.py audit "$PROFILE" "$pub" "$pin" "$WORK/local/pool" "$root" "$TARGET"
for s in 0 23; do
  l=$((s / 23))
  python3 -B verify.py client "$PROFILE" "$OPENING" "$WORK/local/pool" "$root" \
    ../../results/single-root "$pub/registered.bin" "$pin" "$s" "$TARGET" "$l" "$pub/counts-$l-$s.bin"
done
```
