# Q10 normalization at identical states

Use the Python environment and the original p54, p216, p1024, pmax and pnext/wiki00, wiki01, wiki07, wiki16, wiki23 traces of the [normalizer](../normal/README.md). Include the [p1001](../qwen-fold/README.md) trace as a separate control with two trailing words per answer. ROOT is the directory containing p54, p216, p1024, pmax, p1001 and pnext. Run from here.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B scan.py "$ROOT"
```

The script reads the original signed tensors, verifies the [old statistics](../../results/normal/residual.csv), checks both exact decoders and records errors for a changed reciprocal against the real-valued normalizer at each supplied state. It writes [steps](../../results/guarded-norm/steps.csv) and [summary](../../results/guarded-norm/summary.csv). No new rollout or timing protocol is involved. See [I0470](../../../../research/intents/I0470-guarded-norm.md) for the guard hypotheses. Build [the Lean module](../../../../research/Akita/GuardedNorm.lean) with `lake build` from research and use `#print axioms` on each named theorem for the separate audit.
