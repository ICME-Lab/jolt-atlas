# I0561 — change one mass at the existing prefix scale

Keep the model, local environment and [sibling comparison](../grid-prefix/README.md) including its files. Use a separate work and results directory. The script checks registration equivalence and removes its own temporary duplicates of three unchanged files.

```sh
set -e
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
r=../../results/mass-isolation
mkdir -p "$r"
python3 -Bu constants.py "$QWEN" "$r"
python3 -Bu quality.py "$QWEN" "$TEST" "$WORK/mass-isolation" "$r"
```

[constants.py](constants.py) checks the registration and all saturated addresses using [the original grids](../grid-scale/units.py). [quality.py](quality.py) changes only the prefix scaling and the attention mass in the previous runner. It keeps the same signed and energy screens, compiles the widened prime ladder and evaluates every position. Use a fresh work directory on any dependency change. The paired comparison uses whole-request bootstrap with 30,000 draws from 64 items and seed 3570. Counts in paired.csv are expressed as percentage-point differences over all supplied targets. See [O0263](../../../../research/observations/O0263-mass-isolation.md).
