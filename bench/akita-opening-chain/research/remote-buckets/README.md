# Remote public buckets

Use the [Qwen3 setup](../swiglu-quality/README.md) including its fixed JSON panel in the sibling answer-proof directory, the [frozen mask](../../results/sink-quality/masks.csv), and [g26 checks](../../results/swiglu-quality/items.csv). Run from this directory. Use the local MLX environment described there. ROOT is the checkpoint, TEST the loader's WikiText test parquet, GSM the GSM8K test parquet, and WORK an absolute scratch parent. Start with a fresh experiment directory when inputs or code change.

```sh
set -e
d="$WORK/remote-buckets"
r=../../results/remote-buckets
mkdir -p "$d" "$r"
ln -sf "$GSM" "$d/test.parquet"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B experiment.py "$ROOT" "$TEST" "$d" "$r"
python3 -B matched.py "$ROOT" "$TEST" "$d" "$r"
```

The first pass saves all eight trajectories for each request. Expansion gives every retained source its representative score and keeps its own value. This computes an integer population and a value sum implicitly. It permits comparison against ungrouped g26 without changing the rest of inference. Logical slot counts use distinct active representatives. The diagnostic on the final input row uses floating point for the decomposition only. The second pass uses the same logical budgets with contiguous recent keys. Both passes checkpoint in scratch. Reuse only matching checkpoints.

See [O0172](../../../../research/observations/O0172-remote-buckets.md) for interpretation.
