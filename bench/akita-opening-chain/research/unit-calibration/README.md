# Per-layer and GQA-group gain calibration for direct attention

Use the [grid-scale](../grid-scale/README.md) validation data, [grid-holdout](../grid-holdout/README.md) reference cache and [grid-transfer](../grid-transfer/README.md) fixed-unit results. Start with no uc-*.json files in grid-holdout. Use the same local model and Python environment.

```sh
set -eu
mkdir -p "$WORK/uc-results"
python3 -Bu calibrate.py "$MODEL" "$TEST" "$WORK/grid-holdout" "$WORK/uc-results"
```

[calibrate.py](calibrate.py) recreates the g32 arm with separate unit selection for every layer and KV group and checks its prediction hashes and KL against the earlier run. The 12 validation windows start at 16000+20000i with length 512·2^(i mod 3). Take the maximum raw score gap G in each group, or its maximum over the layer. Cap n by both 100 G n² ≤ 95·2^b·32² and an explicit limit 44 for b=16 or 60 for b=17. This heuristic ignores new rounds and downstream changes. It leaves room for a zero tail on the proposed exponent grid.

For the sorted distinct caps, minimize Σ 1/n² over the 224 groups with at most six distinct positive integers n. For any given menu use the largest eligible unit at each cap. Thus one unit serves a contiguous range and can be raised to the first cap of that range. Enumerate ranges by dynamic programming using rational costs. The [placement](../../results/unit-calibration/placement.csv) fixes γ=n/16 before any test prefix. Only phase precision changes between group17 and group17p10.

Use the same mixed projection, Q10 trunk, Q16 reciprocal and Q8 gate as grid-scale. Multiply both balanced gains by γ before rounding. The [labels](../../results/unit-calibration/labels.csv) have peak 65536 and exponent denominator 64√128 γ². Digests cover signed little-endian int16 gains in layer, group, role, channel order and int32 labels in ascending gap order through 2^b−1. Use a zero thereafter. The [trace](../../results/unit-calibration/trace.csv) includes every causal position and the largest unshifted gap at each endpoint. The [scores](../../results/unit-calibration/test.csv) use only the last 128 predictions per window. Test offsets are 92000+8000i with the same length cycle. For [paired differences](../../results/unit-calibration/paired.csv) sample eight windows with replacement in each length stratum 30000 times with NumPy seed 2972. Report the mean and 2.5th and 97.5th percentiles. The changed and correct columns count tokens per window. There is no multiple-comparison adjustment.

See [O0156](../../../../research/observations/O0156-unit-calibration.md) for the interpretation.
