# Replacing selected hidden products by integer affine maps

Use the [local MLX setup and v16 panel](../swiglu-quality/README.md). Obtain the same pinned WikiText-2 validation and test files, GSM8K file, diagonal hashes and original Qwen3-0.6B checkpoint. Preserve the previous sibling layout in WORK, including grid-operators/validation.parquet and answer-proof/fixed.json. TEST is WikiText-2 test for the common loader. The calibration moments use only the validation file.

```sh
set -e
d="$WORK/affine-channels"
r=../../results/affine-channels
mkdir -p "$d" "$r"
ln -sf "$GSM" "$d/test.parquet"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -Bu experiment.py "$ROOT" "$TEST" "$d" "$r"
```

[experiment.py](experiment.py) computes moments of u=U/2²⁰, g=G/2¹⁶ and y=u f(G)/2¹⁰ at all v16 hidden products on the 16 nonoverlapping validation windows of 512 tokens at offsets 8000+16000i. At each unit compare zero, an output mean, a least-squares constant gate and a two-variable regression of y on u and g with intercept. Select the smallest mean squared residual on the calibration rows. Use double precision for fitting and comparison. Round to the nearest integer with ties up. Clip the Q10 slopes to ±32768, recompute the Q30 mean correction after rounding the slopes and clip it to the remaining integer envelope. Revert a candidate violating the slope guard to zero. Verify |c| Mᵤ + 16 |b| M_g + |d| ≤ 32768 Mᵤ from the registered effective columns, using integer square roots. At evaluation the predicted product is cU + 16bG + d, entirely in Q30.

Rank each layer by the selected residual times the squared norm of the signed Down column, using stable ordering. For each fit arm replace the indicated number of lowest-ranked units in all 28 layers. At 256 and 1024 keep the same mask for zero, mean and label. The prune control uses its own smallest zero scores. A smaller sum of isolated losses need not reduce joint error. Preserve the masks and codes only in scratch. [Layer rows](../../results/affine-channels/fit.csv) contain digests, bound checks and selection statistics.

Recompute the original BF16 and v16 references from each fixed history and compare both first-choice digests to the earlier results. Check KL and v16 gaps. Compute D(reference ∥ candidate) in nats, counting all supplied targets including any stop token. A strong prediction has a top-two log probability difference at least one nat. The v_ columns use the v16 reference. Count a 17-bit attention-gap overflow per request at 131072 or higher. Pair whole requests with 30,000 bootstrap draws at seed 3200 and weight means by target count. The paired differences in correct, changed and flips use percentage points over all targets. This is a conditional quality screen. The evaluator expands the full hidden width and gives no speed estimate.
