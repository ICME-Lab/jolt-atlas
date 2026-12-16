# Paired science questions in four option orders

Use [the grid-quality environment](../grid-quality/README.md), library, scratch parent, MODEL and TEST. Set EASY and CHALLENGE to the two downloaded test files for [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc/blob/main/ARC-Easy/test-00000-of-00001.parquet) and [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc/blob/main/ARC-Challenge/test-00000-of-00001.parquet). The shared module checks the text test split on import. This experiment scores only ARC. Use clean local scratch on each new experiment.

```sh
set -eu
mkdir -p "$WORK/grid-choices" "$WORK/choices-results"
cp "$EASY" "$WORK/grid-choices/Easy.parquet"
cp "$CHALLENGE" "$WORK/grid-choices/Challenge.parquet"
python3 -Bu choices.py "$MODEL" "$TEST" "$WORK/grid-choices" "$WORK/choices-results"
```

[choices.py](choices.py) checks the hashes, keeps four options labeled A, B, C and D in that order, and takes the 128 smallest SHA-256 hashes of problem IDs in each set. The 256 items yield 1024 prompts with 87348 tokens in all. The SHA-256 of the serialized tasks is 5e7af5266e35c769164195b6318eaa13bbec06148181bd8473a7ff70ca62d9de. Use the checkpoint chat template with thinking disabled. Append the request to reply with one letter. Compare only the four next-token logits under each of four cyclic rotations, mapping each choice back to the original index. No reasoning tokens or completions are scored.

The [ARC paper](https://arxiv.org/abs/1803.05457) defines the questions. [Sensitivity to order](https://arxiv.org/abs/2309.03882) motivates this diagnostic. Read [individual outcomes](../../results/grid-choices/items.csv) and [totals](../../results/grid-choices/summary.csv) as follows.

- first uses only the original order. ensemble selects the largest arithmetic mean of remapped logits. If logits are the sum of a content score and a position bias fixed across the four orders, each content receives the same total position bias. Interactions of position and presented content survive. Break a single-order tie by displayed order, and an ensemble tie by original order.
- orders records the four selected original letters. stable requires all four to agree and all4 also requires correctness. margin is the difference of the correct mean logit and the highest incorrect mean logit. letter_mass measures how much of the unrestricted next-token distribution lies on the four letter tokens. Neither forced choice nor an ensemble is a free-response accuracy estimate.
- [Paired changes](../../results/grid-choices/paired.csv) compare a to b in each split. Resample original items with replacement, keeping the orders together, 20000 times with seed 71642. Report percentile intervals for differences in percentage points. There is no multiplicity correction. The primary comparisons use the original BF16, compact Q10 and compact mixed arms. Fine mixed is diagnostic. All arithmetic settings follow [O0136](../../../../research/observations/O0136-grid-quality.md). Interpret the results on these subsets and prompts only.
