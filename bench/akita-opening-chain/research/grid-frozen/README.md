# Conditional attention error on fixed model projections

Use Python 3.12 and the Apple silicon setup from [grid-quality](../grid-quality/README.md), with MODEL, TEST and WORK as there. In the same scratch tree supply [the validation split](../grid-operators/README.md), [public phases](../grid-phase/README.md), the digit-budget library and [the alternative gain fits](../phase-gram/README.md). From here run

```sh
set -eu
mkdir -p "$WORK/grid-frozen" "$WORK/frozen-results"
python3 -Bu frozen.py "$MODEL" "$TEST" "$WORK/grid-frozen" "$WORK/frozen-results"
```

[frozen.py](frozen.py) uses the validation file SHA-256 and compiled model checks of the earlier studies. Prefill r14p10 from [grid-aligned](../grid-aligned/README.md) by 128 with zero output rows. Capture integer Q10 projections before Q/K normalization and the corresponding rotated outputs. [Input hashes](../../results/grid-frozen/inputs.csv) cover the token IDs and the concatenation of pre-normalization tensors in order by layer, K before Q, then by successive chunks with each array in C order, signed 32-bit little-endian. Keep only hashes in the repository.

Take the last 32 queries per head and all keys through each query, including itself. The numerical reference maps x to 65536 times the true gain-rotated x divided by sqrt(32 sum(x²)+10⁻⁶·1024²·4096). Use the model's analytic double-precision phase and original BF16 gains. This defines a local real RMS target in Q10 units. The reciprocal control rounds the root down using epsilon code 4295, takes the nearest Q14 reciprocal as in r14p10 and rounds outputs, retaining the real gain-phase combination. Other variants use [the registered coefficients](../phase-gram/README.md) or the direct and shifted rules of the aligned screen. Check all q8q10 selected outputs against the captured r14p10 values. The binary64 dot products of integer codes have a checked absolute sum below 2⁵³. Apply the declared power-of-two shift before dividing by 2²⁰ sqrt(128).

For reference logits x, candidate y, δ=y−x and p=softmax(x), compute one scalar per causal row for each of the following.

- mse is the uniform variance of δ across keys.
- var is its variance under p. On the final query of a selected head of layers 0,13,27, check it by the stacked weighted Gram construction F2798–F2799 to absolute tolerance 10⁻⁹. Head index is (window+layer) mod 16.
- kl is logsumexp(y)−logsumexp(x)−p·δ. Use real Softmax and natural logs. The discrete exponential and mass normalization of the actual forward pass are absent from this score.
- flips count rows changing their first maximum. Gap is in raw integer product units before restoring any shift. over16 counts gaps at least 65536. rows16 and heads16 count affected rows and distinct layer-head pairs.

[Results by window, layer and head](../../results/grid-frozen/heads.csv) report averages over queries, totals and extrema. [Totals](../../results/grid-frozen/summary.csv) retain equal row weights. Operator values come from the separate [coefficient-only study](../../results/phase-gram/totals.csv).
