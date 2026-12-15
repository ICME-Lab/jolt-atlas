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
