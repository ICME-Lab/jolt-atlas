# Causal score fit with integer moments

Use [the phase sweep](../grid-phase/README.md) first with the same absolute MODEL and WORK paths. Preserve the three fitted tables. For Python 3.12 and NumPy 2.5.5 run

```sh
set -eu
mkdir -p "$WORK/phase-gram" "$WORK/gram-results"
python3 -B fit.py "$MODEL" "$WORK/phase-gram" "$WORK/gram-results"
```

[fit.py](fit.py) checks the full checkpoint and input table hashes. It compares 64 random small examples with explicit integer triangles including the diagonal. The target at every frequency is the same pair of BF16 gains in Q24 and public phase in Q20 as [O0137](../../../../research/observations/O0137-grid-phase.md). Thus a gain times a phase has scale 2⁴⁴ and a product of two such coefficients has scale 2⁸⁸. The recorded squared sums use units of 2⁻¹⁷⁶. The moment dot products and local sums of two squares fit signed 64-bit integers. The later products use arbitrary-precision integers.

Use the [causal moment formulas](../../../../research/intents/I0418-phase-gram.md). For each layer and frequency keep the public phase fixed. Seed query and key gains at the original joint or separate solution and also try rounding them after applying reciprocal scales 2^(i/8) for −16≤i≤16, with clipping to ±32767. These seeds alone use floating point. Each candidate gets up to eight alternating sweeps of the two queries then two keys. Minimize each scalar cost exactly conditional on the opposite pair. Accept strict decreases, keeping the previous solution on a tie. Skip refitting Q10/Q4 whose original box exceeds this range. Save gains only for the fitted variants in scratch space, 64 frequencies by 28 layers by four signed little-endian 16-bit gains in Q-low, Q-high, K-low, K-high order. The unchanged phase is needed at inference.

The [totals](../../results/phase-gram/totals.csv) give relative error as the square root of the ratio of sums. The output bound uses F2749 with a Q14 reciprocal and a uniform bound on the absolute phase components at each frequency, separately from the largest sum of the magnitudes of a gain pair. The [layers](../../results/phase-gram/layers.csv) and [frequency records](../../results/phase-gram/scores.csv) use zero-based indices and count each 2×2 block once per position pair. No activations, normalization noise or output rounding enter the fit.
