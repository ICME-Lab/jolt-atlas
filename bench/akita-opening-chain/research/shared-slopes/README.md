# I0519 — shared-root normalization on fixed and generated histories

Use the MLX environment and the complete [quality-confirm caches](../quality-confirm/README.md). WORK is their common scratch parent. Prepare [bounded-scale](../bounded-scale/README.md) with norm.dylib, the original checkpoint at QWEN, the WikiText main test at TEST and the GSM8K main test at GSM. The fixed panel comes from [the fixed-response selection](../answer-proof/freeze.py). Run from this directory.

```sh
set -e
d="$WORK/shared-slopes"
r=../../results/shared-slopes
mkdir -p "$d" "$r"
ln -s "$GSM" "$d/test.parquet"
python3 -Bu generate.py "$QWEN" "$TEST" "$d" "$r"
python3 -Bu audit.py "$r" "$d" "$QWEN"
```

[The Metal implementation](metal.py) checks both branches on synthetic edge cases with arbitrary-precision Python arithmetic. [The driver](generate.py) compares its signed outputs with the independent C++ implementation on 64 fixed histories. It checks all stage counters, final prediction digests and mean losses. It reuses the unchanged BF16 and original r20 token streams and their prompt ordering. The new arm keeps the integer hidden and final normalization changes throughout the full model. Generation resumes only from scratch records with matching code and batch data hashes. Keep the original environment, controls and caches unchanged on a restart.

[The audit](audit.py) uses the quality-confirm independent decoder on all three streams, grades the actual cached tokens and recomputes the eligible paired percentiles and exact binomial grid limits for each integer arm against BF16. [Items](../../results/shared-slopes/items.csv) retain digests, counts and grades. [Batch bounds](../../results/shared-slopes/batches.csv) include the padded evaluation schedule. The [fixed checks](../../results/shared-slopes/fixed.csv) count real sites. [Quality contrasts](../../results/shared-slopes/quality.csv) use the original illustrative tail split. For the comparison with r20 the exact code path is the same, and the band is a sensitivity measure on the reused panel. No new independent family guarantee is asserted.

See [I0519](../../../../research/intents/I0519-shared-slopes.md) and its [axiom audit](../../results/shared-slopes/axioms.log). Use lake build in research and print the axioms of the theorems in Akita.SharedSlopes. Generated lengths play no role in comparing proving work.
