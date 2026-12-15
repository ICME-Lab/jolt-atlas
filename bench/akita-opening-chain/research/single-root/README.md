# One W13 operating point for the non-embedding model

[The construction](../../../../research/intents/I0230-single-root.md) assigns 1024 rows and 2²⁰ columns to each of 373 polynomials. All use the same reordered point. The [host control](../../results/single-root/control.log) covers one full polynomial and the actual catalog and draw geometry.

Run from this directory with a writable scratch directory and the pinned Akita checkout b2a2506e0f3b4f86321106d253c4a8521c434e99.

```sh
out=$PWD/../../results/single-root
RAYON_NUM_THREADS=3 bash run.sh "$AKITA" "$work" > "$work.log"
cmp "$work.log" "$out/control.log"
(cd "$work" && shasum -a 256 -c "$out/reference.sha256")
```

The control expands the setup at the requested capacity. It checks the point and signed sparse-source kernels on the first full polynomial with deterministic coefficients and compares the canonical output of both calculations. Three altered values check sensitivity to changing the point axes, basis-component order and one response sign. These are in-memory comparisons. None is a verifier verdict on a tampered proof.

The SHA3-256 rows in control.log cover canonical little-endian values. Each extension element is two adjacent unsigned 64-bit field residues in basis order. The projected vector is in natural column order, and the partial vector is in block then subring order. The signed response uses 32-bit two's complement words. Row weights, point and shift data are regenerated locally. In the shift stream each byte has the sign in the top bit and a subring position in the remaining bits. The sampler input is deterministic and independent of any proof transcript. The SHA-256 manifest also covers the serialized schedule.

## Full dense diagnostic

Use an absolute scratch directory `$trial`, with `$work=$trial/build` for the host reference above. With NumPy and a Clang build supporting NVPTX, run the following in the source directory. This regenerates [the piece index](../../results/single-root/pieces.csv) from the public tensor offsets. The recorded manifest used Homebrew clang 19.1.7.

```sh
CXX=/opt/homebrew/opt/llvm@19/bin/clang++ python3 -B layout.py "$trial"
cmp "$trial/inputs.sha256" "$out/inputs.sha256"
python3 -B check.py "$out"/h100/rounds*.json
```

Only bundle.tar is needed on the device host. Extract it into an empty directory. As an ordinary user with NumPy, PyTorch and one H100, run the following there. The driver loads the PTX on PyTorch's default stream. See [the recorded versions](../../results/single-root/h100/machine.json).

```sh
tar xJf bundle.tar
sha256sum -c inputs.sha256
python3 -Bu h100.py
python3 -B check.py results/rounds*.json
```

The source generator hashes the flat index XOR a constant and a hashed polynomial index. Different polynomials can permute the same integers. Entries outside the piece heights are zero. One two-GiB signed buffer is overwritten for each polynomial and regenerated on the second pass. The row point is fixed for comparison with the CPU kernel. Tags and client inputs vary across trials. The individual partials are copied to the host after round eight's cut and completion of the remaining rounds. The shift stream is read again only after their digest is computed. It is reused across trials.

The time interval starts before preparing the clients and ends after the response extrema are synchronized. It includes the message and challenge exchanges, column samples, terminal values, partial copy and shift upload. CUDA event intervals include stream stalls and any host synchronization between the corresponding events. The initial control, allocation of the main work arrays, final signed response download, reference checks and file writes are outside that interval. The CPU replay expects 24 passing slots and 96 rejected changes per trial. The checker accepts the 373 terminal model values as inputs. It tests equations and does not authenticate those values.
