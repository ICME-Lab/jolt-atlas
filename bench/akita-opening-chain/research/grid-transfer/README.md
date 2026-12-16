# Independent prefixes for the fixed units and a one-block gain intervention

Run [grid-holdout](../grid-holdout/README.md) for the reference log probabilities and [phase-gram](../phase-gram/README.md) for joint10fit.bin. Use the same environment and WORK parent. Keep the reference files and start without units-*.json caches. Run here

```sh
set -eu
mkdir -p "$WORK/transfer-results"
python3 -Bu test.py "$MODEL" "$TEST" "$WORK/grid-holdout" "$WORK/transfer-results"
```

[test.py](test.py) uses [the direct unit rule](../grid-scale/README.md) on 24 WikiText-2 raw test prefixes from [O0149](../../../../research/observations/O0149-grid-holdout.md). Controls base, shaped10, s77 and grid come from the archived per-window scores. Each new arm uses an independent prompt cache per window. b77 restores the original exponent index and g16 through g40 use a direct exponential with the paired gains and their scale-dependent unit. g32p10 changes phase precision at fixed gain. joint10fit uses the fitted integer gains and public joint10 phases. Repair changes the four gain entries at frequency 50, layer 0. Both of these last arms retain an exponent shift of 16 bits and a Q14 reciprocal.

- [Test windows](../../results/grid-transfer/test.csv) score the final 128 predictions. [Aggregates](../../results/grid-transfer/summary.csv) count changes of the highest logit from the BF16 reference and correct continuations. Strong positions have a reference top-two gap of at least one. Paired intervals in [paired.csv](../../results/grid-transfer/paired.csv) subtract the reference window average and use 30000 length-stratified replicates, NumPy seed 2969. The changed and correct deltas there are counts per 128-position window. The intervals are descriptive with no adjustment for multiple comparisons.
- The [layer trace](../../results/grid-transfer/trace.csv) covers all scored and unscored positions. The row_max column is the maximum absolute value of the live first score in descending order within a row. Q and K peaks are absolute. The ge columns count raw gaps at least as large as the threshold. A zero-padded inactive cell contributes nothing. Every prefix length is a multiple of 128. [Labels](../../results/grid-transfer/labels.csv) use the same signed little-endian digest order as in grid-scale. A blank table digest and zero phase field indicate the original joint10 path. Period zero indicates that the first zero lies above the 65536-entry domain.
- The outputs cover quality and integer ranges under fixed rules. Timing, an end-to-end proof and task performance are separate measurements.
