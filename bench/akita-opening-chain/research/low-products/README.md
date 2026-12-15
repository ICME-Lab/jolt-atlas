# Two comparison products per public histogram

[I0251](../../../../research/intents/I0251-low-products.md) measures the low digits of the first 24 public requests at every layer of the fixed Maverick integer model. Each client sees only its own layer proofs. This stage assumes a fixed source of keys, public counts and an independently supplied terminal per layer. The comparison has no new commitment. Authenticating the keys, quotient corrections, nonlinear trace, model connection and final decision is further work.

## Packet and reduction

Use the [fixed role order](../../results/late-scale/layout.csv). For logical role j the physical index of row i and time t is

    i + 1024 t + 2^20 (floor(j/2) + 32 (j mod 2)).

[The worker](worker.py) waits for the routed additions to the shared down product. Q and K use the signed rotated value or a scale of 4096. From this integer Y it stores the low 17 bits of 2^e (Y + 2^(k−1)), where k and e are public shift and lift. A dummy has key −1 and contributes the multiplicative identity. The router has only 128 live rows. The final vocabulary projection enters the prediction check alone.

A count file is 131,072 unsigned little-endian 32-bit counts in increasing key order. Hash the file with SHA3-256. The [local verifier](low.py) binds the request catalog, model source, role map, bit count, layer, client and digest to generate two poles in the quadratic extension of the field modulo 2^64−59. For each pole z the product of z−key over the live leaves must equal the product given by the public counts. The worker checks both independently.

Each extension element is a canonical little-endian pair of 64-bit limbs. A proof starts with both roots. Each subsequent round sends one endpoint and the degree-two coefficient of the product sum. The known weights u,v recover the other endpoint from the current claim. Send the right endpoint instead when v vanishes. Every level closes with the two ordered child evaluations. Each 32-byte message updates the challenge state and contributes one new scalar. The first 25 levels use 1 through 25 rounds, retaining the copy coordinate after the new sibling coordinate. At the last level remove the secant correction t(1−t)(z₁−z₀)² times the multilinear read of the intersection of both child masks. The interpolated pole now suffices.

The last 25 rounds process the row, time and five pair bits. After 20 folds [the kernel](low.cu) divides each surviving child by its role lift using a public inverse. The last bit's weights absorb the two complementary products. The [identities](../../../../research/Akita/LateScale.lean) apply even if the sum of these weights vanishes. The worker checks the final normalized read in a separate scan of the keys in logical order. This scan includes scaled dummy contributions. It supplies the experimental trusted input.

A layer proof is 377 messages or 12,064 bytes. A single client receives 579,072 proof bytes, 25,165,824 public count bytes and 768 independently trusted bytes for 48 layers before any transport compression. The [archive](../../results/low-products/h100/transcripts.bin) concatenates the 1,152 records in layer-major, slot-minor order. Each 12,112-byte record consists of the 32-byte count digest, 16-byte trusted read and proof. Only two complete histograms are archived. For the other 1,150 records the reader explicitly trusts both recorded roots and the digest too. Replaying this archive cannot independently verify the unarchived counts.

## Reproduce

Use the unpacked [shift-opening inputs](../../results/shift-opening/h100/inputs.sha256) as PRIOR. Use absolute paths and enable assertions. In this directory run the commands below with Clang 19 and a Python environment providing NumPy and PyTorch. The control uses the original integer model on CPU and a separate three-bit product tree.

```sh
set -eu
here=$PWD
mkdir -p "$WORK/send"
clang++ --cuda-device-only -O3 -ffp-contract=off -std=c++17 -x cuda --cuda-gpu-arch=sm_90 \
  -S -nocudalib -nocudainc -Wall -Werror -I../single-root -I../model-opening low.cu -o "$WORK/model.ptx"
clang++ -O3 -ffp-contract=off -std=c++17 -x c++ -shared -fPIC \
  -I../single-root -I../model-opening low.cu -o "$WORK/host.so"
python3 -B package.py "$PRIOR" "$WORK"
tar xJf "$WORK/bundle.tar" -C "$WORK/send"
(cd "$WORK/send" && shasum -a 256 -c inputs.sha256 && PYTHONPATH=. python3 -B "$here/control.py" "$WORK/host.so")
```

Use the [volume and idle monitor](../volume/README.md#automatic-idle-detection) and the [same device environment](../maverick-products/README.md#recreating-the-worker). Run h100.py in a clean unprivileged worker directory. The driver appends complete records as it progresses. Use a fresh output directory on every attempt. Retain the source and proof manifest for comparison.

Run the independent CPU audit with `python3 -B verify.py ../../results/low-products/h100`. For a single layer and slot, run `python3 -B verify.py L S COUNTS TRUSTED PROOF` with the three binary files and the two zero-based indices. Only the distribution of these inputs supplies the independent trust boundary.
