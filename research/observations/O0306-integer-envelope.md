---
id: O0306
from: [I0601, I0559, I0580, F4016, F4017, F4018, F4019, F4020, F4021, F4022, F4023, F4024, F4025, O0305, E04252, E04253, E04254]
keywords: [Qwen3-0.6B, integer envelope, signed digit, normalized direction, model identity, margin, once24, feed-forward update]
---

# The last occupied ladder point closes the reference-domain gap

For the [registered integer model](../../qwen3-proof/README.md) assume the range and algebraic checks have established the signed digit intervals, the modular row equations and common values for all reads. In the [direction certificate](../Akita/RegisteredRow.lean) d is an admitted ladder point, h a signed word and

    x = d h + c u + l − floor(d/2)
    0 ≤ u < 2ᵏ,   0 ≤ l < 65536,   d = 65536 + (2ᵏ−1)c.

Even at d = 65536 the zero high digit gives the complete rounding interval. The familiar estimate |x| ≤ 32768d + floor(d/2) does not by itself give the reference condition |x| < 2⁵⁵ from d < 2⁴⁰. At k = 24 the upper slot c = 65536 is excluded. Smaller bands end at or below 2³⁹. Consequently d ≤ 2⁴⁰−2²⁴+1 and |x| ≤ 2⁵⁵−8,355,840 for every admitted coordinate. No extra check on x is needed under these hypotheses.

The moment and sparse correction lifts yield the first passing divisor among all admitted grid points, including crossings of a band boundary. A second certificate on the same input and radius fixes the same code even if the overlapping digits differ. The improvement has magnitude ≤ 2⁵⁴ even for 1024 entries of magnitude ≤ 2. The parser caps support at 64. That particular limit is unnecessary for the integer lift.

## Static model input to the induction

The [independent recomputation](../../bench/akita-opening-chain/research/qwen3-soundness/integers.py) used only pinned integer bytes and the authenticated device registration. It checked the signed tiles and shifts, all three wide corrections, the tied radii and zero tail, monotonicity of 131,072 mass entries and the minimum absolute argument in each of the 4,769 constant label runs. For each exact linear row w and checked norm bound R use floor(√(R² Σ wᵢ²)). Apply nearest rounding only at actual rounding boundaries. In attention repeat each V head twice and use nonnegative mass totaling 4096. In the FFN bound both linear Up forms and both SiLU values per channel, then sum the absolute Down products. The two Down maxima may be at different output coordinates.

[All 28 layers](../../bench/akita-opening-chain/results/qwen3-soundness/integer-layers.csv) agreed with the converter's independently loaded report. These [caps](../../bench/akita-opening-chain/results/qwen3-soundness/integer-model.json) apply to every input on the stated direction balls.

| Quantity | Absolute upper bound |
|---|---:|
| Tied radius | 1,414 |
| Final raw dot | 726,915,454,720 |
| QKV numerator | 92,183,063,184 |
| Rounded Q, K, V | 1,406,602 / 913,671 / 881,305 |
| Gate key | 840,664,306 |
| Up base and remainder projection | 309,739,901 / 654,561 |
| Attention addition | 878,552,870,522,880 |
| FFN addition | 151,552,775,838,070,622 |

The addition caps meet the 2⁶¹ premise in F4023. They apply to true updates, so a proof must first identify the rounded projections, mass crossing, shared addresses and label values. The check uses no average case or prompts. It does not recover the model from the registration digest or verify the registration procedure in Lean. Cryptographic extraction, reader correspondence and proof completeness remain distinct.
