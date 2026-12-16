# Public lanes at a matched score count

Use the [common-mass setup](../common-quality/README.md) and [frozen history](../answer-proof/freeze.py) in the same scratch parent as [the normalization comparison](../norm-history/README.md). Run after its full r20 controls exist. Use WIKITEXT_TEST as in the other common-mass scripts. Only the saved prompt and complete response histories enter these logits.

```sh
set -e
mkdir -p "$WORK/public-lanes" ../../results/public-lanes
python3 -Bu scan.py "$QWEN" "$WIKITEXT_TEST" "$WORK/public-lanes" ../../results/public-lanes
```

The [driver](scan.py) checks all BF16 and unmodified r20 prediction digests against the earlier records, the public attention table, the 128 selected groups, exact row counts and a transposed example on every layout. The cached partials are reusable only under the same data, code and environment. A digit means an ASCII digit anywhere in the string decoded for an individual token with the pinned tokenizer. Each priority uses strictly public prefix information. The last response token is scored without being fed back as an input.

Compare original visibility, 32+96 and four policies each at P+64 and P+96. Use every target for KL from the BF16 stream and target NLL. Margin at least one refers to the leading two BF16 log probabilities. Resample the 64 requests as pairs 30000 times, seed 3570, weighting by targets within each resample. Percentage changes of discrete counts are per hundred targets. The primary comparison was fixed in E03570. Others are exploratory.

For each count use the [strip convention](../strip-proof/README.md) with tree cap 2²¹ and up to 1% slack. The paired reduction byte estimate excludes the final table, framing and other proofs. All counts retain 192 full query heads. This is a proof layout and numerical study. It has no elapsed-time estimate and no coverage claim about new generations.

See [the rule](../../../../research/intents/I0506-public-lanes.md), [all requests](../../results/public-lanes/items.csv), [summaries](../../results/public-lanes/summary.csv) and [differences](../../results/public-lanes/paired.csv).
