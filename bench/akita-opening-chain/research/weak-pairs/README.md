# I0527 — schedule and radix audit

Use the [same Akita checkout and Rust toolchain](../sink-proof/README.md) as the other standalone plans, Python 3 and a fresh absolute scratch directory. Run from this directory.

```sh
set -e
bash plan.sh "$AKITA" "$WORK/weak-pairs"
python3 -B room.py ../../results/weak-pairs
```

[plan.sh](plan.sh) takes the single-group planner and signed contract from [causal](../causal/layouts.rs). It writes the seven cases at each height, then [reloads](../weak-division/audit.rs) each binary with the same contract. Keep the catalogs in scratch. The [digests](../../results/weak-pairs/roots.sha256) describe the run. The source and fold radices vary independently. [room.py](room.py) can replay just the arithmetic from [profiles.csv](../../results/weak-pairs/profiles.csv).

Use the negative and positive endpoints of checked_balanced_digit_representable_bounds in crates/akita-params/src/sis/decomposition_digits.rs. Multiply the full fold difference diameter by the geometric sum of source digit weights. With a balanced b-bit table take R=2^(b−1) and B=Z+LR. For m independent multipliers use B′=B·L^(m−1). Test the least integer radix larger than the bound and the indicated power of two. A blank field is inapplicable to a single plane. The number of residues is ambient degree divided by carrier degree. The physical maps and weak products are premises.

[O0240](../../../../research/observations/O0240-weak-pairs.md) interprets the standalone sizes. [F3544–F3549](../../../../research/Akita/WeakPairs.lean) and [the Lean audit](../../results/weak-pairs/axioms.log) are conditional on the field relations and certified products.
