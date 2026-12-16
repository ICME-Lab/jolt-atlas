---
id: O0138
from: [I0092, I0160, I0172, I0267, I0271, I0285, I0286, I0406, I0410, O0135, O0136, E00359, E00368, E02841, E02847, E02856, E02857, E02862]
keywords: [Qwen3-0.6B, operator precision, attention weights, exponential table, gate, residual, validation, KL divergence]
---

# Increasing the height of the exponential table changes this profile most

[Validation conditions](../../bench/akita-opening-chain/research/grid-operators/README.md) use twelve held-out WikiText-2 validation windows on the same local BF16 checkpoint with 1536 labels in all. Hold the seven projection tensors at the mixed precision in [O0136](O0136-grid-quality.md). Compare each arithmetic change separately with compact mixed. BF16 predicted 666 correct labels. The integer controls trade different kinds of agreement.

| Change | Mean BF16 KL | Paired KL difference and 95% interval | Top changes | Strong changes | Correct labels |
|---|---:|---|---:|---:|---:|
| Compact mixed | 0.049346 | reference for differences | 169 | 10 | 671 |
| Reciprocal Q16 | 0.048002 | −0.001343 [−0.002250,−0.000381] | 167 | 12 | 675 |
| SiLU gate Q8 | 0.033007 | −0.016339 [−0.018387,−0.014188] | 150 | 6 | 684 |
| Rotation Q10 | 0.043892 | −0.005453 [−0.006576,−0.004392] | 163 | 11 | 672 |
| Exponential Q11 | 0.017785 | −0.031561 [−0.035075,−0.027878] | 91 | 0 | 672 |
| Gap step 1 | 0.050767 | +0.001421 [+0.000305,+0.002643] | 172 | 13 | 672 |
| Exponential Q8 | 0.035032 | −0.014314 [−0.016941,−0.011754] | 128 | 7 | 670 |

Q8 gates, Q10 phases and both larger exponential tables lowered KL separately in every window. Only the Q11 change removed all strong-margin top changes here. It alters the peak from 127 to 2047 and extends the last nonzero bin, leaving the spacing fixed. The gap-only arm divides the spacing by sixteen while retaining the Q7 amplitude. These controls do not isolate the cause within the exponential table, and the improvements need not add. The less accurate gap-only arm can still help in other combinations.

The four changes to the tied vocabulary and residual grid gave differences from −0.000610 to +0.000334. All four [intervals](../../bench/akita-opening-chain/results/grid-operators/summary.csv) span zero. For this background the first place to spend precision is the nonlinear arithmetic. [Per-window results](../../bench/akita-opening-chain/results/grid-operators/validation.csv) permit different contrasts. This is an exploratory screen. It supplies no performance guarantee for a new combination or a conclusion about general reasoning ability.
