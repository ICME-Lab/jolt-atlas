# I0515 — isolate exceptions on the initial run

Set TRACE to the same local input directory as [the guard replay](../energy-guard/README.md). With NumPy run

```sh
set -e
mkdir -p ../../results/prefix-energy
python3 -Bu scan.py "$TRACE"
```

[The driver](scan.py) reads 57 state rows per input token from each of the ten histories. It checks the initial run for exact equality of X at every stage and compares energies, high counts, guard counts and interval charges against the earlier results. A stage edge is counted at the ending stage. Each row of [marked.csv](../../results/prefix-energy/marked.csv) counts exceptions at one zero-based input position. The [aggregate file](../../results/prefix-energy/fixed.csv) includes several alternative partitions. Initial_run and after_run partition all by token equality. First and suffix split off one position. Second_third and rest partition suffix. Keep these views separate.

Dense and naf use the respective 48-unit pre-rounding budgets with q=65437. B_dense and B_naf repeat the cut at q=65536. These are hypothetical eligibility tests at the saved states. Guard compares the sum of adjacent integer radii to 8388607. All high counts here concern X. No output is substituted for a later input.

## Propagated controls

Use the [norm-history environment and its completed panel](../norm-history/README.md). The third argument selects the already built integer library and measurement module. WORK is the same scratch parent.

```sh
python3 -Bu prefix.py "$QWEN" "$TEST" "$WORK/norm-history" ../../results/prefix-energy
```

[The replay](prefix.py) saves one-token additive counts and the sum of per-request differences against that one-token run. First_step equal to 57 means all tested stages matched. The digest includes both X and Y in stage order for the single-token run. Repeat_vs_first and full_vs_first count mismatches of the first position. Unequal counts mismatches within a repeated initial run. Other refers to 284,284,76325. Full replays the shortest complete item, comparing its output digest and all instrumented integer fields to the earlier full panel.

For the [seven r20 denominator rules](../bounded-scale/README.md) run the same replay after their complete trajectories.

```sh
python3 -Bu prefix.py "$QWEN" "$TEST" "$WORK/bounded-scale" ../../results/prefix-energy
```

The [output](../../results/prefix-energy/bounded-scale.csv) splits wide and short rows, numerator rules, packed bits and forced shifts. The same initial-vector, repeat and counter checks apply.
