---
id: O0315
from: [I0412, I0413, I0459, I0539, I0610, F2742, F2744, F2745, F2746, F4123, F4124, F4125, F4126, F4127, O0137, O0313, E04311, E04314, E04315, E04316, E04317, E04319, E04330, E04332]
keywords: [Qwen3-4B-Instruct-2507, Qwen3.5-0.8B, weight quantization, rank one, virtual SwiGLU, BF16, fixed point, error budget]
---

# The best single grid still loses fine operator structure

## Fixed normalization gains and a common label

For each model take three contiguous, nonrandom samples of 64 FFN channels. Use rows 0 through 63 at layer 0, a central panel at half depth and the last 64 at the final layer. The [pinned byte ranges](../../bench/akita-opening-chain/results/qwen35-transfer/ranges.csv) give a folded Up row x and Down column y on each channel. Apply the ordinary gain at Qwen3 and 1 + weight at Qwen3.5. Retain BF16 values as dyadic numbers before any product rounding.

Evaluate the channel operator xyᵀ in Frobenius norm with the scalar activation held at a common nonzero value exactly represented on both grids. The existing labels satisfy f₈ = 8f₅ in this control. At fixed input exponent 8 and prefix exponent 34 a single pair uses joint exponent p = 18 with f₈ or p = 21 with f₅. Fix the symmetric magnitude cap 32767. For the mixed rule take U,D by half-up rounding the weights at scale 4096. Let u,d be their half-up quotients by eight, with remainders a,b. Its matrix in this control is

    (UDᵀ − abᵀ) / 2²⁴.

This identity compares the actual retained mixed terms and does not grant the omitted fine-by-fine term. The different label choices will have different errors away from this control.

## Exact sweep

With magnitudes g,h and common dyadic denominator D, minimize

    ‖g hᵀ − D u vᵀ‖² = XY + D (D R T − 2 U V).

X,Y and R,T are squared lengths of targets and codes. U,V are the matching inner products. F2744 aligns signs. F2742 supplies two nearest vectors along rays. If the target has norm at most P and a feasible residual has norm at most Q in code units, F4125 allows the first ray to stop at squared length P+Q, provided both orientations are tested. The partner can be longer. F4126 rejects a direction when even its optimal real partner cannot improve the incumbent. The number of unit events on a short ray is bounded by F4127. See [ShortGrid](../Akita/ShortGrid.lean).

Round at exact rational thresholds, taking the higher magnitude at a tie. For x ≤ M, unequal thresholds (2k+1)/x differ by at least 1/M². The [sweep](../../bench/akita-opening-chain/research/qwen35-transfer/short_grid.py) uses an integer sort key with finer spacing and visits all tied entries together. F2746 gives a nonincreasing partner scale at positive energy. Recompute each winning factor from its threshold and check the optimum price by a separate signed Gram expansion. A seeded 160-case comparison used exhaustive products in dimensions 3 and 2 with magnitudes 0 through 1, 2, 3 or 4.

## Results

Each [relative error](../../bench/akita-opening-chain/results/qwen35-transfer/short-summary.csv) is the square root of summed squared discrepancies divided by summed squared reference norms. The dyadic control chooses a split among all integer exponents from 0 through p separately for every channel. Use the smaller exponent first in the even-split control for odd p.

| Model | Joint p | Even split | Best dyadic | Optimal pair | Mixed |
|---|---:|---:|---:|---:|---:|
| 0.6B | 18 | 1.979% | 1.510% | 1.433% | 0.234% |
| 0.6B | 21 | 0.597% | 0.567% | 0.504% | 0.234% |
| 4B | 18 | 2.958% | 2.781% | 2.550% | 0.372% |
| 4B | 21 | 1.087% | 0.949% | 0.897% | 0.372% |
| 0.8B | 18 | 7.705% | 7.692% | 7.421% | 1.036% |
| 0.8B | 21 | 2.793% | 2.792% | 2.608% | 1.036% |

The optimal pair never beat the mixed rule in any of the [1152 channel comparisons](../../bench/akita-opening-chain/results/qwen35-transfer/short-grid.csv). The median number of 4B short ray states for the two orientations combined was 20552.5 at p = 18 and 56769.5 at p = 21. The maximum at p = 21 was 122737. Saturating each of 2560 raw magnitudes would admit over 83 million individual events on just one side.

At a scalar label held exact the direction error remains important. The comparison motivates retaining the mixed precision or changing the representation. The objective ignores correlations with Gate and neighboring channels, normalization changes and all feedback. A selected panel can be atypical. Neither ranking nor percentage is a language-quality measurement. See the [reproduction instructions](../../bench/akita-opening-chain/research/qwen35-transfer/README.md).
