# Axis certificates on the Q10 populations

The screen follows [I0333](../../../../research/intents/I0333-axis-screen.md) and uses the input layout of [the attention replay](../attention/measure.py). Use Python 3.11 or later with NumPy and the public root whose inputs match [these hashes](../../results/plateau-plans/sources.sha256). Run from this directory.

```sh
python3 -Bu screen.py "$PUBLIC_ROOT"
python3 -B audit.py > ../../results/axis-screen/audit.log
```

Use one numerical library thread. The output directory contains [head rows](../../results/axis-screen/heads.csv) and [case summaries](../../results/axis-screen/summary.csv). The arithmetic compares every bound to the full integer score matrix, checks live positive counts, maximum gaps and all ties against the [prior record](../../results/attention/quotient.csv), and requires both coarsened masks to be subsets of the preceding mask. The maximum-product guard in the score routine keeps the integer dot products exact in binary64. A second guard for the signed 64-bit arrays uses the actual maximum magnitude M. The rotated channels are bounded by 2M. Per coordinate the sum of absolute matched charges is bounded by 40M² on those channels. For the shifted quadratic |z|≤2M gives at most 28M². The population guard leaves additional room for the signs, score and threshold.

- All charges and the sum of the original row budgets use scale four. `switch` counts the 64 possible rotations used. `axis_max` is the largest magnitude of either unrounded axis label. `skip`, `bin1` and `bin16` count omissions under the exact labels and two outward grids.
- `rows` and `keys` count participating endpoints with an exact omission. `net8` and `net16` assume one or two bytes removed per omitted position and six bytes per participating endpoint. The procedure waives all other costs listed in the intent.
- `bestSkip`, `best8` and `best16` select by the named metric within each head, retaining all positions when the best score is nonpositive. Ties use native, rotary, choice, square in this order. Coarse counts use the same selection. `hits` counts heads with at least one omission. The two top columns sum omission counts in the named number of leading heads per case.

The audit starts from the saved tables. It does not rerun the same function evaluation or reconstruct a PCS proof.
