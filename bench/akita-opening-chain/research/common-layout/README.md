# Signed source schedules and predecessor coefficients

Use [Akita b2a2506](https://github.com/LayerZero-Labs/akita/tree/b2a2506e0f3b4f86321106d253c4a8521c434e99), Rust 1.99.1 and Python with NumPy. Run from this directory. Supply a fresh absolute scratch path.

```sh
bash plan.sh "$AKITA" "$WORK"
python3 -B steps.py ../../results/common-layout
```

The [schedule probe](plan.sh) uses the [signed configuration](../causal/layouts.rs) at 16 bits and [grouped planner](../layer-groups/plan.inc) with fixed opening basis 3. It checks the group's own length and emits both native catalogs to scratch. The [profiles](../../results/common-layout/profiles.csv) contain sizes and SHA256 for base and paired artifacts, with setup, root and recursive counts in field elements. Paired rows include the 20-variable late polynomial. Each space-separated geometry reports the width, ring dimension, subring dimension, positions, live blocks, inner digits, log basis, image rows and two challenge weights.

[steps.py](steps.py) rounds scaled exponentials by taking the floor after adding one half in NumPy float64. Integer calculations after that point include the predecessor sentinel and the zero tail. Each [result](../../results/common-layout/steps.csv) includes a SHA256 of the actual little-endian signed 32-bit entries. See [O0162](../../../../research/observations/O0162-common-layout.md) for the scope and selection.
