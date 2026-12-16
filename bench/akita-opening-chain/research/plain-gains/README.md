# Hybrid Q/K gain certificates for the unrotated channels

Use Python 3.12 and NumPy 2.5.5 with the static [gain-slice cache](../qwen-gates/README.md). From this directory run

```sh
python3 -B certify.py "$GATE_CACHE"
```

[certify.py](certify.py) checks the hash of every input range against [the recorded slices](../../results/qwen-gates/slices.csv). Decode each unit-offset BF16 gain into exact multiples W of 2⁻²⁴. Use integer arithmetic for the coefficient, radius, factor and loss checks. No activation data, FP8 release or full checkpoint is needed.

For a domain of B=2^bits entries take the largest C below 260000 for which the following test succeeds. Round √(4295 C²/(4294·16·256²)) up to a multiple R of 2⁻¹⁶. Require floor(2(R+8)²)<B. With γ=n/256, choose the maximum n per layer for which the rotated operator bound and the ideal unrotated product each fit C and C² respectively. The first 64 channels use 32 rotary pairs with the [minimax rule](../head-budget/README.md). Their integer bound is 257 times the maximum absolute Q8 gain code. The last 192 positions admit one Q16 factor per role. The real target in combined units is |Wq Wk| n²/2³². Keep the two signs separately.

- Budget 0 means n=256. Other budgets limit the number of distinct n. Enumerate subsets of the sorted layer maxima and take the largest eligible n in the subset at each layer. Minimize the sum of 1/n². Any smaller used unit may increase up to the least layer limit in its class. This is a spacing heuristic. The exponential uses peak 65536 and denominator 256γ². The T column is a floating-point estimate of its first zero.
- q8 rounds the square root of each product target to a multiple of 256 and respects C. q16 rounds it to the nearest integer. fit uses [the certificate](../../../../research/intents/I0428-plain-gains.md), with all inequalities checked on the exact target and smaller factor assigned to Q. Digest the two 256-channel arrays in Q then K order as signed little-endian int32. The rotary entries are Q8 and unrotated entries Q16.
- product_rel is the relative Euclidean error over all unrotated coefficient products after removing n². mean_linear is the mean over layers of the sum of the integer loss divided by n². mean_envelope adds the rounding cross term and expresses the sum of bounds in the physical exponent units 1/(256γ²). max_gap_all is the largest gap certificate among all three rules at the same menu. These are properties of coefficient arrays and uniform bounds. The terms of the error bound can have incompatible maximizers.

See [per-layer results](../../results/plain-gains/layers.csv), [summary](../../results/plain-gains/summary.csv) and [axioms](../../results/plain-gains/axioms.log).
