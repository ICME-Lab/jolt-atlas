# Operator sensitivity with mixed projection weights

[O0138](../../../../research/observations/O0138-grid-operators.md) describes the screen. Use the environment, MODEL, TEST, digit-budget library and parent scratch directory from [grid-quality](../grid-quality/README.md). The shared module validates the test split on import. The evaluation here uses only the [validation split](https://huggingface.co/datasets/Salesforce/wikitext/blob/main/wikitext-2-raw-v1/validation-00000-of-00001.parquet). Supply its path as VALID and use clean scratch space.

```sh
set -eu
mkdir -p "$WORK/grid-operators" "$WORK/operators-results"
cp "$VALID" "$WORK/grid-operators/validation.parquet"
python3 -Bu measure.py "$MODEL" "$TEST" "$WORK/grid-operators" "$WORK/operators-results"
python3 -B summary.py "$WORK/operators-results"
```

[measure.py](measure.py) checks the validation bytes and token stream. Start fresh at offsets 16000 + 20000i, i = 0 through 11. Rotate lengths 512, 1024 and 2048, scoring the last 128 predictions with full-vocabulary logits. Use the same prefix and cache rules, per-token KL from BF16, strong margin ≥ 1 and label loss in nats as in grid-quality. [summary.py](summary.py) resamples four windows per length with replacement and computes 20000 percentile replicates with seed 28047 for paired mean KL differences from mixed. Wins count windows with lower KL. These intervals describe the validation sample. No multiplicity correction or model selection adjustment is made.

For every integer profile use the same directly rounded Q12 projection matrices except for Q10 gate weights. Start with Q10 tensors, Q14 reciprocal precision, Q4 gate and rotation, and Q7 exponentials capped at 127 with 16 address units per step. The first six changes alter one of these settings. The exponent peaks are capped at one less than the power of two. The gap0 change uses one address unit, keeping Q7.

## Wider tensor diagnostics

- fixed_low uses directly rounded Q12 embedding and head weights. Carry a Q12 residual by adding the old Q10 updates scaled by four. Hence the two low bits of this residual are the two low bits of the embedding. This probe also changes how the residual normalizer rounds.
- res12 uses the same Q12 residual but rounds the O and down projections to Q12 directly. For both modes compute the integer root at the larger input scale, raise the epsilon term accordingly and use the numerator 2³⁰ so that the final normalized result still uses a shift of 24. res12_wide raises this numerator to 2³² and shift to 26. Q/K norms and activations remain Q10 in all three. These modes score the Q10 output of the final norm against Q12 tied weights.
- all12 uses a Q12 tensor grid including embedding, normalized representation, values, residual and logits. The same mixed weight codes are used. Adjust the score shift and epsilon for the input scale. The Q4 gate and phases and Q7 exponential settings remain fixed.

Each run records [window metrics](../../results/grid-operators/validation.csv), [paired summaries](../../results/grid-operators/summary.csv) and local temporary reference logits. These dimensions do not specify a complete range proof.
