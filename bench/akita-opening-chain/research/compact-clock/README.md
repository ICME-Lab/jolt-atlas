# Compact fractional clock replay

From here run with Python 3.12 and NumPy 2.5.5 after the [fine clock probe](../fine-clock/README.md).

```sh
mkdir -p "$WORK"
python3 -B compact.py ../../results/fine-clock "$WORK"
```

[compact.py](compact.py) uses the recorded c,C,e and threshold B. It regenerates the shared table and bin endpoints and checks that the shift and mark calculation matches direct nearest with upward ties on binary-scaled products. It tests both constant-gate horizons from the [previous replay](../../results/fine-clock/bias.csv), using the same definition of real retention. The 4096 initial phases are i/4096. The start and end mantissas use either 11 or 16 bits of phase as midpoint index. The starting exponent is zero.

- [range](../../results/compact-clock/range.csv) records numbers of tested inputs by branch and the maximum absolute log-rate error with both increments clipped at 16. The shift column counts d from 1 to 31 and use_mark counts d=32.
- [bias](../../results/compact-clock/bias.csv) records integer ticks, absolute change from the previous increment in bits, and errors for both horizons and index widths. The start and changed columns are for initial phase zero. Changed compares actual short retention to the corresponding 59-bit and 11-bit-index run. Mean and maximum are over all 4096 start phases.
- [summary](../../results/compact-clock/summary.csv) sums counts over heads, averages the means, takes maximum of each maximum, start and diff column. It counts head instances even when parameters coincide.
- [Axioms](../../results/compact-clock/axioms.log) document the arithmetic statements for [I0422](../../../../research/intents/I0422-compact-clock.md). The replay does not evaluate proof time or closed-loop model outputs.
