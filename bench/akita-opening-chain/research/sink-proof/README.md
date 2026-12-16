# A paired-pole public attention proof

Use a checkout AKITA of [b2a2506e0](https://github.com/LayerZero-Labs/akita/tree/b2a2506e0f3b4f86321106d253c4a8521c434e99), Rust 1.99.1, Python 3.11 or later, and macOS time -l. FIXTURES is the absolute WORK of [the mask experiment](../sink-quality/README.md) after panel export. BUILD is a new absolute scratch directory. With CARGO_TARGET_DIR and AKITA_QA unset, from this directory run

```sh
here=$PWD
bash build.sh "$AKITA" "$BUILD"
cd "$BUILD"
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864
python3 -Bu "$here/trials.py" "$BUILD/target/release/sink-proof" "$FIXTURES" "$here/../../results/sink-proof"
```

[build.sh](build.sh) extracts the field, commitment setup, channel, sumcheck and [fraction reduction](../attention/fraction.inc) of the reference and runs the dev tests. Pin the catalog digest printed by plan to the trusted value in [trials.py](trials.py). The harness checks the [fixture hashes](../../results/sink-quality/fixtures.csv), registered table and policy against the supplied masks. The Rust reader accepts masks of either prescribed size. The application must check the particular mask. Q,K,V,Y are public. A caller attaching a larger proof must link each tensor to its intended place.

[main.rs](main.rs) checks every output on the producer, commits one signed-limb frequency polynomial and opens it through native Akita. [domain.rs](domain.rs) generates paired leaves and contracts public intervals on the reader. See [I0434](../../../../research/intents/I0434-sink-proof.md) for the reductions, schedule and conditional field errors. The paired copies have the same numerator even on padding. With zero padded gap the denominator difference remains constant in every leaf. The full tail has 229376 diagonals and 32768 holes. Count both policies at the actual physical block sizes.

For each of four rounds launch a new producer and an independent reader per treatment, alternating the order of the treatments. Retain exact completed pairs in BUILD only to resume an interrupted run with unchanged inputs, binary and machine. The [producer](../../results/sink-proof/prove.csv) warm seconds start after setup and public input binding. Include advice construction with dense live scores, randomized projection, histogram, commitment, tree descent, terminal table and opening. The [reader](../../results/sink-proof/verify.csv) warm interval starts after reading the three framed packet parts and side file. It includes parsing, projections, range checks, interval contractions and opening verification. The producer terminal field is zero because leaf work is inside its tree. Bound adds the public read and digest to warm. Wall includes process overhead, setup and I/O. RSS is the peak resident set in bytes. The verifier wire column counts read time in seconds. Producer wire counts bytes of packet plus advice. Joint adds all public bytes once.

[Summary](../../results/sink-proof/summary.csv) lists per-treatment medians, ratios of medians and paired ratios, skipping zero denominators. [Negative cases](../../results/sink-proof/tamper.csv) modify the last full treatment individually and restore it, checking both files and the original public sources. No generation, linkage of public arrays, private model, succinct disclosure or end-to-end speed is measured here.
