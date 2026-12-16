# I0513 — bounded denominator and switch controls

Use the [Q10 trace setup](../reverse-scale/README.md) at TRACE and the [64 frozen requests and environment](../norm-history/README.md) with the original Qwen3-0.6B checkpoint at QWEN. WORK is the common parent of the temporary subdirectories. Run the norm-history control first to provide the original r20 predictions.

```sh
set -e
d="$WORK/bounded-scale"
r=../../results/bounded-scale
mkdir -p "$d" "$r"
clang++ -O3 -std=c++17 -shared -fPIC -Wall -Wextra -Werror norm.cpp -o "$d/norm.dylib"
python3 -Bu fixed.py "$TRACE" "$d/norm.dylib"
python3 -Bu scan.py "$QWEN" "$TEST" "$d" "$r"
python3 -Bu ../norm-history/paired.py "$r"
```

The fixed replay uses ten earlier input histories and the original 57 states of each. It checks the largest-energy row of each stage in each candidate against a Python integer calculation, plus the four overlapping error sums, denominator charges and key bounds against [the preceding experiment](../../results/reverse-scale/steps.csv). The second replay runs each rule throughout the same r20 model. All target tokens, previous tokens, FFN and attention arithmetic stay fixed. The hidden and final normalization change. Query and key norms stay unchanged. It also compares BF16 and r20 control prediction hashes and the principal integer maxima with the earlier controls.

Upper is the rank-one ceiling, lower uses the [bounded floor](../../../../research/intents/I0513-bounded-scale.md) with ceiling fallback. Dense and naf use the earlier dense and nonadjacent slopes respectively. Mixed and rank_switch use naf up to the largest energy allowed at the common width, then dense and upper respectively. Inspect the [integer kernel](norm.cpp) for the root comparisons, integer widths and asserted input domain.

Rows count token-stage pairs. Forced counts sites with r≥65536. Index bits give the sum of the smallest uniform width per row times 1024. Initial and error in millionths report the maximum row Euclidean error before and after rounding up to the next millionth. Peak is the maximum absolute output error at one site. Only the alternatives have the 48 and 64 budget checks. No proof bytes other than index payload, proof timings, task generation or generalization estimates are included.

[History totals](../../results/bounded-scale/summary.csv) use token weighting. [Contrasts](../../results/bounded-scale/paired.csv) reuse the paired history draws from norm-history. Reproduce the [first-token comparison](../prefix-energy/README.md) after the full runs.
