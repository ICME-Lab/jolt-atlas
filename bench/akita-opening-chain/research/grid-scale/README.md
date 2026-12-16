# Non-dyadic gain units for a direct gap

Use the checkpoint, corpus, reference cache and environment in [grid-balance](../grid-balance/README.md). With an empty set of scale-*.json results under grid-operators run

```sh
set -eu
mkdir -p "$WORK/scale-results"
python3 -Bu units.py "$MODEL" "$TEST" "$WORK/grid-operators" "$WORK/scale-results"
```

[units.py](units.py) starts from unrounded gains in the BF16 checkpoint. The control b77 first rounds independently balanced Q8 gains and uses the old exponent index gap >> 2. For gA set γ=A/16, multiply both continuous balanced gains by γ before coding and replace the exponential. Use Q8 phase except where p10 indicates Q10. As in b77 each Q/K output has a further seven-bit shift built into the direct shaped divisor. Changing phase precision also changes this divisor. All models use the same mixed projection codes, Q10 residuals, Q16 trunk reciprocals and Q8 gate grid.

The continuous score unit after removing γ² is 1/(64 γ²). For gA the code at D is floor(65536 exp(−D/(64√128 γ²))+1/2). Fix the integers by the NumPy procedure. Do not recompute transcendentals from field elements. [Digests](../../results/grid-scale/labels.csv) cover the gain array (layer, role, coordinate in little-endian int16) and first 65536 labels in ascending order (little-endian int32). Use the final zero thereafter. Inference can store just the positive prefix and a single zero. The proof table length is a separate choice.

Use only validation windows. On each run the last 128 output distributions supply KL, loss and prediction statistics. The trace covers all live pairs and the peak over all layers and attention heads. Paired mean differences subtract b77 for each of 12 windows and use the percentile interval for 30000 resamples of 12 windows with NumPy seed 2959. A win is strictly lower KL. See [scores](../../results/grid-scale/validation.csv), [trace](../../results/grid-scale/trace.csv), [summary](../../results/grid-scale/summary.csv) and the [interpretation](../../../../research/observations/O0153-grid-scale.md).
