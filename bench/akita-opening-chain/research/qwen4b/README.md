# Larger Qwen text decoders

Use the complete pinned language decoder, normalization and tied embedding caches described in the [transfer study](../qwen35-transfer/README.md). In particular, finish the two decoder downloads and digest checks used in [O0337](../../../../research/observations/O0337-tied-quality.md). Keep their temporary working directory as `work`. No model data is committed here. Commands start in the checkout root.

## Static envelopes

```sh
base=bench/akita-opening-chain/research/qwen4b
export VECLIB_MAXIMUM_THREADS=3 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3
python3 -B "$base/single.py" "$work"
```

[The sweep](single.py) reads the same byte ranges as the reference decoders and uses NumPy with assertions. Each row sum of squares is exact in FP64 by the operand bound. Use Python integer square roots for the Cauchy bounds. In the last projection use nonnegative chunks whose sums each have fewer than 2⁵³ units and restore their powers of two with Python integers. Cross-check the first row, middle row and maximum row with direct integer sums. Indices start at zero. The `fine8` line uses the full pair at Q40. The three coarser variants change only the bound on the label, with a corresponding prefix shift. The `no_lift` column tests a more conservative reserve of 2⁶⁰ units. See [O0349](../../../../research/observations/O0349-fine-prefix.md).
