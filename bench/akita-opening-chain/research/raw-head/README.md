# Raw Q and K energy screen

Use the original [signed input files](../guarded-norm/README.md) under ROOT, the [mass-five reference](../small-norm/README.md) and the original BF16 Qwen3-0.6B snapshot in QWEN. The script checks the model file digest and the site and high-part counts of all 280 attention entry traces. Use Python 3.11 or later with NumPy and run here.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B bounds.py "$ROOT" "$QWEN"
```

[The script](bounds.py) splits the signed scaled matrix into two radix-65536 parts. With 1024 entries per dot, even the absolute sum of products of unsigned low parts is below 2⁴². Binary64 GEMMs and their cross-term additions are exact. The script switches to Python integers before reconstruction when the upper part could make a sum of 128 absolute entries exceed the signed accumulator. Conditional direct projections check their own absolute product budgets, then sum squared entries as Python integers.

See [I0474](../../../../research/intents/I0474-raw-head.md), [all heads](../../results/raw-head/bounds.csv) and [summary](../../results/raw-head/summary.csv). Run `lake build` from research and inspect `#print axioms` on each theorem of [RawHead](../../../../research/Akita/RawHead.lean).
