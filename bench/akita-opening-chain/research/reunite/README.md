# One model opening for independent layer endpoints

[I0252](../../../../research/intents/I0252-local-products.md) connects the [public count proof](../low-products/README.md) and [the partial row method](../row-sum/README.md). All 1,152 low-product proofs are generated live. The controller keeps the 300 GB source volume. The proof uses the same 373-polynomial Akita model registration. The harness retains explicit trusted inputs for the local trace.

## What each slot checks

Each live position has an unrounded output Y, offset h, lift t and a 17-bit key L. The integer G is the floor of t(Y+h)/2^17. The normalized terminal D from the two occurrence products reads (z−L)/t. Supply a separate high correction C reading (z+2^17 G)/t−h. Dummy positions contribute 1/t to both. Their difference C−D reads the raw outputs, including rotation or the plain factor 4096 on Q and K. The test generates C by an independent scan of the unshifted values. Authenticating the high words remains necessary.

Use the ten row coordinates, ten time coordinates and six logical role coordinates from each terminal. The last sibling bit is the low role bit. Fold the seven low rows against two public planes for ordinary and rotated projections. The second plane applies the transpose to adjacent sine coefficients before interpolation. This gives two time vectors for this layer and slot. [The worker](reunite.py) stores the ordinary output rows N, sixteen routed gate and up rows G and five combined down rows D. The last two family names here denote vectors, separate from the integer and denominator above. A head reads 198 pieces, with zero padding on the last, in an extra group. It has no shift.

[The common proof](merge.py) binds each client's trajectory and head through a 24-leaf tree before sampling 49 coefficients. The tree uses five siblings for slots 0 through 15 and four for slots 16 through 23. A quadratic sumcheck over ten row and four role bits evaluates the mixture. The ordinary contribution uses the role-zero marker. Unused routed roles are zero. At the new row and role points x,y, each layer gets the multiplier given by its mixture coefficient times the overlap between its local row weights and eq(x). The ordinary inputs also get eq(y,0). For the two routed groups contract their old role weights against eq(y) and put that factor on the corresponding input segments. Each shared down input also gets its piece's eq(y) value.

The common model tags are the 16 role weights and their first five values in order. The 52 input families have disjoint layer segments. [The kernels](reunite.cu) preserve the original column permutation. The final 20 rounds read all 373 model polynomials at the same point. For column challenges q, the Akita point is the concatenation of q[0:3], q[8:15], x, q[3:8] and q[15:20]. The session hash includes the model pin and the local, common and column histories. The [formal statements](../../../../research/Akita/Reunite.lean) concern the contraction and conditional interactive errors only.

## Encoding

All field elements are canonical little-endian pairs of 64-bit limbs. An isolated packet starts with the four-byte Akita proof length. Each layer contributes its 16-byte denominator D, the occurrence proof after the two roots, and seven 32-byte local messages. A client verifies the first 24-way tree path from its own history, then 14 pairs of endpoint samples with paths, the model anchor path, and 20 more pairs with paths. In the quadratic rounds the missing value at one is recovered from the running claim and the value at zero. Finish with the 373 evaluations and the Akita proof.

The archive side file contains one 32-byte count digest, two 16-byte roots and C per layer. Its suffix contains the head and the 52 projected inputs. Thus it uses 4,688 bytes with the count boundaries assumed. For verification from public counts, supply the 48 count files and check the digests and products. The 3,072 bytes of count boundaries can then be derived. The remaining 1,616 bytes must still be authenticated independently. Neither the other clients' packets nor their inputs are needed. The two retained public files exercise one layer each. In the other cases the CPU audit assumes recorded digest and roots. All histograms were checked in the live driver.

## Reproduce

Build from this directory with the unmodified [shift-opening](../../results/shift-opening/h100/inputs.sha256) and [low-products](../../results/low-products/h100/inputs.sha256) archives unpacked in OLD and PRIOR. Use absolute paths, Clang 19 and a Python environment with NumPy and PyTorch. Use a clean directory for WORK.

```sh
set -eu
here=$PWD
mkdir -p "$WORK/send"
clang++ --cuda-device-only -O3 -ffp-contract=off -std=c++17 -x cuda --cuda-gpu-arch=sm_90 \
  -S -nocudalib -nocudainc -Wall -Werror -I../single-root -I../model-opening reunite.cu -o "$WORK/model.ptx"
clang++ -O3 -ffp-contract=off -std=c++17 -x c++ -shared -fPIC \
  -I../single-root -I../model-opening reunite.cu -o "$WORK/host.so"
python3 -B package.py "$OLD" "$PRIOR" "$WORK"
tar xJf "$WORK/bundle.tar" -C "$WORK/send"
(cd "$WORK/send" && shasum -a 256 -c inputs.sha256 && PYTHONPATH=. python3 -B "$here/control.py" "$WORK/host.so")
```

Use the [bounded lifecycle](../volume/README.md#automatic-idle-detection) and [device instructions](../maverick-products/README.md#recreating-the-worker). A run appends records and requires a fresh results directory. Check the externally pinned registration. The original occurrence archive must match byte for byte. For CPU checks use the independent Akita verifier as OPENING and an empty directory TARGET. The audit reconstructs each packet from the controlled archive. The last two invocations use one client's files and one public histogram at a time.

```sh
set -eu
export RUST_MIN_STACK=67108864 RAYON_NUM_THREADS=3
ulimit -s 65520
pub=../../results/reunite/h100
pin=37891bd32838bb113b00f02de067a51e9159991d2fe6e67b130e15daa3e885c5
python3 -B verify.py audit "$pub" "$pin" "$TARGET"
for s in 0 23; do
  l=$((s / 23))
  python3 -B verify.py "$OPENING" ../../results/single-root "$pub/registered.bin" "$pin" "$s" \
    "$TARGET/packet-$s.bin" "$TARGET/expected-$s.bin" "$l" "$pub/counts-$l-$s.bin"
done
```
