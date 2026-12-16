# Paired Gated DeltaNet moments with the original feedback

Use Python 3.12, NumPy 2.5.5, a C++17 clang++ and the [bias clock study](../retention-energy/README.md). Run here

```sh
python3 -B evaluate.py
```

[evaluate.py](evaluate.py) builds [gram.cpp](gram.cpp) in a temporary directory and runs the 4096-step cases at effective key dimension 1, 16 and 128. A smaller dimension means a fixed subspace containing every write. At every step the coordinate key is independent uniform in that subspace and the shared value is an independent fair sign. The code implements the [moment relation](../../../../research/intents/I0431-feedback-gram.md) and regenerates the original clock with binary64 exp2 and nearest midpoint mantissas. It checks all endpoint exponent and mantissa pairs.

Inspect [heads](../../results/feedback-gram/heads.csv) for the mean squared discrepancy, its cross moment with the reference, mean squared reference, absolute allowance and relative RMS. In [summary](../../results/feedback-gram/summary.csv) the mean gives each head equal weight. Pooled uses the square root of the ratio of sums of energies. Minima include ties. per_head_mean averages the minimum ratio across W per head.

The short check enumerates every coordinate-key sequence at dimensions 1 and 2 for length 8. At fixed keys each input value appears linearly, so summing the second moments for the eight consecutive unit impulses equals the expectation over independent signs. Compare all three moments under five expiration cutoffs and three schedules, including jumps across multiple exponents. Require absolute agreement within 10⁻¹². For the large sweep check the reference by a geometric series, the moment determinant and the absolute error against the [prior bound](../../results/retention-energy/heads.csv).

The [Lean checks](../../results/feedback-gram/axioms.log) cover local identities. See [O0160](../../../../research/observations/O0160-feedback-gram.md) for results and limits.
