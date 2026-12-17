# I0558 — complete prime ladder histories

Use the [fixed panel](../prefix-history/README.md), the [prime ladder](../factor-direction/README.md), Qwen3-0.6B and the local MLX environment from [level-history](../level-history/README.md). Retain those sibling results. Use a fresh scratch directory when changing input files or dependencies.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -Bu quality.py "$QWEN" "$TEST" "$WORK/grid-prefix" ../../results/grid-prefix
```

[quality.py](quality.py) compiles the widened C++ ladder with trapping undefined-behavior instrumentation, checks all selected nearest quotients, all energy sums and both score signs on one row per call plus all support and fallback rows. The extra host matrix and polynomial checks use the last position of the first request at layers 0 and 27. Model and arithmetic digests, per-request summaries and paired contrasts are in [results](../../results/grid-prefix). The weak-product check is disabled on split64. The final score projection uses h=8 with the adjusted final gain. The digests cover directions and ladder logs. No model or generated text is in the results.

In paired.csv, kl and nll subtract the named comparison. bf_nll subtracts that comparison's BF16 reference from the candidate's NLL. correct, changed and strong_changed use percentage points over all targets. Resample 64 complete items with replacement 30,000 times using seed 3570. All intervals are exploratory. See [I0558](../../../../research/intents/I0558-grid-prefix.md).
