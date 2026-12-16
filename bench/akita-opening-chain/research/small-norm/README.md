# Single-remainder normalization

Use the [guarded-normalization environment and traces](../guarded-norm/README.md) and its saved step table. Prepare an absolute work path for the Rust scratch directory and the pinned [Akita checkout](../sink-proof/README.md). Run here.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B scan.py "$ROOT"
bash plan.sh "$AKITA" "$WORK/small-norm/layout"
```

The [scan](scan.py) reads the original tensor stream, checks the prior conditions, recomputes each candidate using integer operations and aggregates errors in binary64. It writes [individual steps](../../results/small-norm/steps.csv), [gain profiles](../../results/small-norm/gains.csv) and [summary](../../results/small-norm/summary.csv). The [planner](plan.sh) uses the signed contract of the earlier state study, one group, opening log three and no chunking. It [prices](../../results/small-norm/prices.csv) each layout and checks the saved catalogs through the [root reader](../weak-division/audit.rs). Catalog bytes stay in scratch. The [digests](../../results/small-norm/roots.sha256) identify the measured inputs. No timing or whole-proof claim is made.

See [I0471](../../../../research/intents/I0471-small-norm.md) for the inference rule. Build [the Lean module](../../../../research/Akita/SmallNorm.lean) with `lake build` from research and use `#print axioms` on its named theorems.
