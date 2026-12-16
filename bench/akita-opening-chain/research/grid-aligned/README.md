# Aligned and root-based Q/K normalization

Use the same local setup and fresh validation work products as [grid-operators](../grid-operators/README.md). From this directory run

```sh
set -eu
mkdir -p "$WORK/aligned-results"
python3 -Bu aligned.py "$MODEL" "$TEST" "$WORK/grid-operators" "$WORK/aligned-results"
python3 -B ../grid-attention/summary.py "$WORK/aligned-results"
```

[aligned.py](aligned.py) uses the matched prefixes and [attention code](../grid-attention/README.md), replacing the learned gains and phases by separate direct roundings. These arms do not use the fitted binary tables. Work files starting with aligned- cache individual results. Start fresh per version. The default r16 arm uses mixed projection weights, Q10 tensor units, Q8 gains, Q8 phases, Q16 reciprocals, Q8 SiLU activation and unit exponential spacing with peak 65536 and the [mass rule](../../../../research/intents/I0414-mass-grid.md). The output-rotation shift is 32. r14p8 and r14p10 change the reciprocal to Q14 in all norms and use Q8 or Q10 phases. r16tr14 retains Q16 only in Q/K. Other r16 suffixes change the SiLU activation precision, the projection weight grid or omit the mass adjustment.

Direct divides the signed gain-rotation combination by h times 2ᵘ using the integer RMS root. Shaped applies the [odd grid](../../../../research/intents/I0419-root-grid.md) above 65535. The suffix 10 changes phase precision and increases u by two. The s arms start at shaped Q8/Q8 and the two digits name extra Q and K shifts. On this sample every divisor fits the intended branch. The implementation computes the grid directly and records the largest divisor. The proof directory, fallbacks for larger inputs and reciprocal certificates are separate mathematical candidates.

[Window data](../../results/grid-aligned/validation.csv) and [paired summaries](../../results/grid-aligned/summary.csv) follow the earlier script with r16 as reference except for the two shaped to direct comparisons. [Trace](../../results/grid-aligned/trace.csv) includes Q/K root minima and maxima, maximum adjusted divisors, adjustment sizes and counts for the norm rows. For reciprocal controls the column called divisor_max records h. Counts of small roots use the unadjusted divisor. Shaped counts only positive adjustments. The excess_den check verifies that 65535 times the adjustment is strictly below four times that divisor. The Softmax columns remain separate.
