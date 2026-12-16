# I0515 — isolate exceptions on the initial run

Set TRACE to the same local input directory as [the guard replay](../energy-guard/README.md). With NumPy run

```sh
set -e
mkdir -p ../../results/prefix-energy
python3 -Bu scan.py "$TRACE"
```

[The driver](scan.py) reads 57 state rows per input token from each of the ten histories. It checks the initial run for exact equality of X at every stage and compares energies, high counts, guard counts and interval charges against the earlier results. A stage edge is counted at the ending stage. Each row of [marked.csv](../../results/prefix-energy/marked.csv) counts exceptions at one zero-based input position. The [aggregate file](../../results/prefix-energy/fixed.csv) includes several alternative partitions. Initial_run and after_run partition all by token equality. First and suffix split off one position. Second_third and rest partition suffix. Keep these views separate.

Dense and naf use the respective 48-unit pre-rounding budgets with q=65437. B_dense and B_naf repeat the cut at q=65536. These are hypothetical eligibility tests at the saved states. Guard compares the sum of adjacent integer radii to 8388607. All high counts here concern X. No output is substituted for a later input.
