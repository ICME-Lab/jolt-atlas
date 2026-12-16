# Q12 energy lifting

Use the environment of the [cell experiment](../head-cells/README.md) including its saved results and paths. Run here.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$WORK"
python3 -B plan.py "$QWEN"
clang++ -O3 -std=c++17 -fPIC -shared ../head-cells/scan.cpp -o "$WORK/score.dylib"
python3 -B test.py "$ROOT" "$QWEN" "$WORK/score.dylib"
python3 -B stress.py "$QWEN"
```

The [plan](plan.py) computes conservative integer registration bounds and the two types of [table](../../results/norm-lattice/tables.csv). The [frozen input scan](test.py) tests all 28 layers with the original p1001 entry states and compares its mixed fixed TV and maximum addresses with the earlier scan. It records unmodified coordinates once, under mixed. Each score comparison uses its own actual Q and K. The [stress scan](stress.py) uses binary64 only to select a large direction before integer replay. A platform-specific final input tie could change the stress numbers.

See [I0477](../../../../research/intents/I0477-norm-lattice.md) and [O0191](../../../../research/observations/O0191-norm-lattice.md). Run `lake build` from research and inspect `#print axioms` for each theorem of [NormLattice](../../../../research/Akita/NormLattice.lean).
