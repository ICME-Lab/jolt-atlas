# Fixed initial and recent positions on selected KV groups

Use the environment, weights, test file, scratch parent and validation inputs of [the generation comparison](../unit-reasoning/README.md). The [24 reference arrays](../grid-holdout/README.md) are in the sibling grid-holdout scratch folder. The unit-reasoning scratch folder supplies the original base generations. Set WORK to a new sibling folder containing the identical GSM8K test file named test.parquet. From this directory run

```sh
python3 -Bu policy.py panel "$QWEN" "$WIKITEXT_TEST" "$WORK" ../../results/sink-quality
python3 -Bu policy.py rollout "$QWEN" "$WIKITEXT_TEST" "$WORK" ../../results/sink-quality
python3 -Bu ../unit-reasoning/budget_frontier.py ../../results/sink-quality ../../results/unit-reasoning ../../results/sink-quality
```

[Policy](policy.py) uses the [g26](../grid-transfer/README.md) direct-from-BF16 integer path. At each of the 12 validation prefixes of [unit calibration](../unit-calibration/README.md), compare the two attention heads of each physical KV group with full and shortened visibility at the same full-history inputs. Sum squared changes across both heads, positions and channels, multiplying by 2048 divided by the prefix length. Rank by ascending score, breaking ties by layer and group. The [mask file](../../results/sink-quality/masks.csv) fixes both query heads together. Its local flag is per group. The summary counts query heads. The shuffled assignment uses NumPy seed 3018. No test result changes these assignments.

Each policy runs its own trajectory. [Test records](../../results/sink-quality/test.csv) compare the last 128 logits of each of 24 independent resets to BF16. The margin threshold is one natural log unit. [Paired differences](../../results/sink-quality/paired.csv) use 30000 resamplings of whole prefixes within length strata and seed 3018. Correct and changed differences are counts per 128 positions. Log divergence and loss differences are per token. Dense MLX kernels implement the masks. Their running times do not measure a sparse prover.

The full and sink128 fixtures use offset 100000. Export a byte per group, a zero-extended little-endian i32 table, and layer-major integer Q,K,V,Y in head, time, channel order. Q and K are i16, V and the rounded attention Y are i32. Only [sizes and hashes](../../results/sink-quality/fixtures.csv) are retained here. They identify the exact stage boundary for [the proof](../sink-proof/main.rs).

Generation uses just the predeclared 128-group policy and [the original 256 prompts and sampler](../unit-reasoning/README.md). [Peak gaps](../../results/sink-quality/generation-gaps.csv) exclude left padding and all inputs past the last real prediction. The [items](../../results/sink-quality/items.csv) include the full-history counterfactual pairs for consistency. [Work](../../results/sink-quality/work.csv) counts actual live pairs. No public disclosure or proof checking is assumed by the generation screen.
