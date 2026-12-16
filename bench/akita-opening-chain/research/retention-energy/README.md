# A fixed divisor budget for the two sources of clock error

Use Python 3.12 and NumPy 2.5.5 with the [fine](../fine-clock/README.md) and [compact](../compact-clock/README.md) bias sweeps. Run here

```sh
python3 -B retention.py
```

[retention.py](retention.py) uses b=1/2, arbitrary common keys of norm at most one and scalar values of absolute size at most one. Number writes from 1 through N. Use v for the real decay rate in bits, u=inc/2³² for the corresponding tick rate. Put S(d,N)=Σ_{i=0}^{N−1} 2^(−2di) evaluated with expm1. The baseline radius is √(S(v,N)/3). At age i the reference retention is 2^(−vi). The candidate unexpired coefficient is 2^(n_{N−i}−n_N) s_{N−i}/s_N using exponent n and mantissa s from cumulative ticks with a 16-bit midpoint lookup.

- full is the Euclidean norm of the coefficient difference divided by √S(v,N). Evaluate up to min(N,⌈38/min(u,v)⌉) terms. The remaining squared difference is bounded by twice the sum of the two squared tails. To bound the candidate use R=(2H+1)/(2H−1) · 2^(1/65536). The endpoint mantissa pairs change an exact tick weight by at most the factor R, accounting for two phase errors and two nearest rounds. The normalized squared tail is below 10⁻²¹ throughout. The numerical replay uses binary64 and does not certify transcendental rounding.
- G=R√(S(u,N)/S(v,N)) bounds the matched unexpired radius relative to baseline at every prefix by [F2937](../../../../research/Akita/RetentionEnergy.lean), setting the other targets to zero. expiration is 3G·H/(s_N(2^W−4)) if n_N−n_1>W and zero otherwise. total adds full and expiration. An absolute value-code rounding term would require the units and the errors of a specified trajectory.
- lost uses the norm of the real coefficients outside the candidate window. truncated replaces each such candidate coefficient by zero before comparing with the reference, leaving all other coefficients unchanged. Both normalize by √S(v,N). These metrics ignore feedback changes.
- The [summary](../../results/retention-energy/summary.csv) averages each head equally and reports the 95th percentile and maximum. Head minimum counts include ties. See [O0159](../../../../research/observations/O0159-retention-energy.md) and [the inequality checks](../../results/retention-energy/axioms.log).
