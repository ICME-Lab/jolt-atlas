# Same-step pairs on the prior coordinate stress

Use the [split-gate setup](../split-gate/README.md), its full 48 prime records, the original 4096-position clocks and NumPy. From here run

```sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$WORK" ../../results/pair-clock
clang++ -std=c++17 -O3 -shared -fPIC -Wall -Wextra -Werror scan.cpp -o "$WORK/pair.dylib"
python3 -Bu scan.py "$WORK/pair.dylib"
```

The [driver](scan.py) preserves every position, pattern, seed and gain. Its two unrounded comparisons use exponent cutoffs 8 and 9. Only 24+24 uses cutoff 8. Both RMS comparisons are reported. Each arm uses a single coordinate key and the query on that coordinate. In each coordinate convention the write in original units is jU/(g s), including the zero gate. Recompute the prime query and write RMS against [the old test](../../results/split-gate/integer.csv). All values in the dyadic control use the old rate with 2³¹ replacing the prime.

[The integer kernel](scan.cpp) implements the [three denominator schedules](../../../../research/intents/I0512-pair-clock.md). It checks the two equations, each digit, the diagonal, the error intervals, the accumulator budget and selected sums against direct reconstruction. The nearest columns compare the same current inputs to independent rounding. The prime and dyadic columns count different innovations across whole trajectories. The dyadic column is unused in the prime arm. Squared query energies use Python integers. The maximum bit length is before multiplying by the scale of the following normalization. The peak column concerns absolute error after restoring common units. See [trials](../../results/pair-clock/integer.csv) and [summary](../../results/pair-clock/summary.csv).
