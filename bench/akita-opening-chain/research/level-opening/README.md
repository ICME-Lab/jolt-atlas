# I0535 — opening one registered Qwen3-0.6B panel mixture

Use [the exact registration and plans](../level-model/README.md), the [pinned Akita checkout and Rust toolchain](../sink-proof/README.md), NumPy, macOS time -l and the original QWEN directory. WORK is an absolute scratch parent, with the level-model layouts available. From here run the following with no concurrent timing workload.

```sh
set -e
d="$WORK/level-opening"
r=../../results/level-opening
mkdir -p "$d" "$r"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$d/target}"
bash build.sh "$AKITA" "$d"
exe="$CARGO_TARGET_DIR/release/level-opening"
for action in prepare audit measure
do
    python3 -Bu measure.py "$d" "$exe" "$WORK/level-model/layout" "$action" "$QWEN"
done
python3 -B summary.py "$r"
```

[weights.py](weights.py) generates finest signed integers in layer order, U,D,V,O within a layer and row-major within each tensor. It checks the registration digests. The [driver](measure.py) verifies all four signed schedule hashes. [main.rs](main.rs) generates independent answers from the finest integers and checks exact registration packing. Signed 16-bit storage wraps with a public carry. After dividing by 64 a carry is worth 1024, equal to the carry on a ten-bit base. The square also shifts the first digit by 16. Anchor bytes are separated from the side table. The public registration digest covers the tag, input pin, catalog, anchors and side records. Tests derive x, 63 mixing coefficients and z from the pinned data and trial index. The Akita application domain includes the registration, trial, target and reduction message.

Audit uses eight trials per layout, with changed target, first reduction byte and middle PCS byte checks on trials 1 and 4 through 7. Plain always uses z=1/8. Timing uses four process orders with four trials per process. Trial zero has the common fine argument at the same x and mixture in all layouts. Trials 1–3 use the same x and mixture with a fresh general argument on all but Plain. Verification includes statement reconstruction, reduction and PCS checking. Negative tests are excluded. Setup, read, preparation, registration and RSS are process values repeated for its four rows. The [summary](summary.py) checks audit agreement and labels Plain trials 1–3 as fixed.

See [O0250](../../../../research/observations/O0250-level-opening.md) for the measured comparison.
