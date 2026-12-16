# Shared scale for the output mean

Use the inputs described in [the previous study](../rotary-rectangle/README.md), its prices.csv and the original attention statistics. From this directory run

```sh
mkdir -p ../../results/sparse-mean
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B scan.py "$ROOT"
```

[scan.py](scan.py) recomputes integer attention and a projected feature read for each head. The 0 and 1 tails are disjoint. Use the smaller forced set with a default of zero in a tie. The even variant has s=2 ceil(B/(2d)), e=0. The dyadic comparison uses the two windows of width 2^floor(log₂ d) on the half slack. The tests of d≤361 and d≤512 count potential rows for a triangular dictionary and a bounded concave quadratic.

Per row, simple_bits charges a 10-bit scale, a parity bit on odd scales, one orientation bit, unary exception count k with terminator and ceil(log₂ binom(128,k)) bits for the rank of the exception set. naive_bits omits the orientation bit and always sets the default to zero. even_bits needs nine bits for half the even scale. entropy_bits is an empirical marginal entropy calculation with rank bits retained. No encoder is timed. The previous column includes the response checks of the rotary study. The total substitutes one key per output and one per row for its two per-output slacks.

See [O0206](../../../../research/observations/O0206-sparse-mean.md) and the [Lean result](../../../../research/Akita/SparseMean.lean).
