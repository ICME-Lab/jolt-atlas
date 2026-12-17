# I0543 — one-refinement generation

Follow [the earlier task setup](../shared-slopes/README.md) with its unchanged BF16 and r20 caches, local checkpoint, fixed panel and test sets. Use the C++ library built in [level-history](../level-history/README.md) with the mass-12 extension.

```sh
set -e
d="$WORK/short-prefix"
r=../../results/short-prefix
mkdir -p "$d" "$r"
ln -s "$GSM" "$d/test.parquet"
cp "$WORK/level-history/stage.dylib" "$d/stage.dylib"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -Bu generate.py "$QWEN" "$TEST" "$d" "$r"
python3 -Bu audit.py "$r" "$d" "$QWEN"
```

[generate.py](generate.py) uses the two-word [Metal directions](metal.py), checks the recorded weight digests, compares with the widened C++ reference on every fixed history and samples the separate task panel. Use a fresh scratch directory for any change of environment, input artifacts or controls. [audit.py](audit.py) repeats the quality-confirm decoder, token hashes, correctness, address eligibility and the independent percentile and exact binomial calculations against BF16. The paired comparison with r20 uses the same estimator in the driver. The maximum and minimum columns of batches.csv are chosen-divisor bounds over the batch including padded execution. The column named second reports whether a second trial occurred. See [O0258](../../../../research/observations/O0258-short-prefix.md).
