# Separate Qwen3 test windows after choosing the validation arms

Use Python 3.12 and [the same local environment](../grid-quality/README.md) with MODEL and TEST as there. Build the digit-budget conversion library and run the [public phase fit](../grid-phase/README.md) to supply grid-phase/joint10.bin under the common WORK parent. Start with an empty grid-holdout scratch directory. From here run

```sh
set -eu
mkdir -p "$WORK/grid-holdout" "$WORK/held-results"
python3 -Bu test.py "$MODEL" "$TEST" "$WORK/grid-holdout" "$WORK/held-results"
```

[test.py](test.py) imports [the original arms](../grid-quality/run.py), [fitted attention](../grid-attention/attention.py) and [aligned variants](../grid-aligned/aligned.py). It verifies the model, corpus, token and fitted phase hashes. Each mode reuses its cache only in the same scratch directory. No text, checkpoint or model activations are part of the results.

The test offsets are 92000+8000i, i from 0 through 23. Context 512, 1024 and 2048 rotate eight times. Windows and labels are disjoint from the earlier 24 test windows. All contexts start from an empty cache. Prefill by 128. Score the last 128 next-token targets per window, with no sampling. BF16 uses the MLX model path, including its own normalization and attention code. KL is forward KL from the BF16 vocabulary distribution in nats. Strong means the BF16 top-two margin is at least one natural log unit.

[Per-window scores](../../results/grid-holdout/test.csv) include hashes of the 128 predicted token IDs as little-endian int32. [Means](../../results/grid-holdout/summary.csv) use equal window weights. [Paired differences](../../results/grid-holdout/paired.csv) are mode minus ref, dividing count differences by 128. Draw 30000 paired bootstrap samples with replacement of eight windows independently within each length, NumPy seed 2908. Report 2.5 and 97.5 percentiles. The negative and positive counts are by window before resampling. These intervals describe only the observed windows and do not correct for multiple comparisons.

[Attention](../../results/grid-holdout/mass.csv), [root](../../results/grid-holdout/roots.csv) and [aggregate](../../results/grid-holdout/counts.csv) columns follow [the validation definitions](../grid-aligned/README.md). In particular the gap is the raw integer maximum minus score, over all visible causal pairs. The counts cover the entire prefix, including positions before the scored suffix. Local changes count individual attention output coordinates altered by the mass adjustment relative to direct division at the same inputs. No runtime comparison is made.
