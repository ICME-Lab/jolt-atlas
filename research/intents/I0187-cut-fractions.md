---
id: I0187
from: [I0001, I0145, I0150, I0152, I0154, I0156, I0158, I0169, I0172, I0175, I0180, I0181, I0185, I0186, F0753, F0754, F0755, F0756, F0757, F0759, F0760, F0929, F0930, F0931, F0976, F0978, F1059, F1061, F1063, O0020, O0034, O0041]
keywords: [LogUp-GKR, fractional sumcheck, subtree, cut, denominator, shared fold, communication, lookup groups, Qwen3-0.6B]
---

# Can the quotient proof share its upper levels without keeping seven fraction trees in memory?

[LogUp-GKR](https://opencryptology.org/2023/1284) and [Logup*](https://opencryptology.org/2025/946) give the fraction check and its weighted table. [Sable §7.3](https://arxiv.org/pdf/2611.14083#page=24) combines table reads across chunks. [I0181](I0181-chunked-residues.md) already uses that option. Here the target is the repeated proof of the inputs to the lookup, which consumes 7 · 678 · 16 bytes before the table check. Use the [scalar boundary](I0186-cut-forest.md) on the numerator and denominator coordinates together.

## Statement and draw order

Fix the existing 28-layer inputs and shifts, including the [sparse corrections](I0185-saturated-gaps.md). Each four-layer group contributes 2²⁵ leaves at height 1,024. Merge sixteen leaves at a time. Pad the group axis with a virtual eighth group of (0,1) pairs. Send the seven real root pairs in order and reject zero denominators. Use three fresh high coordinates to reduce these to one claim on the two raw coordinates. Interpolation of ratios is wrong here. Actual addition of fractions is reserved for the original check against the table. If that check uses projected chunks, its weights must follow the commitments and the seven roots.

Prove the upper tree down to the level of sixteen-leaf cells. In the final upper round collect each pair of cells at the already folded low coordinates for each group. Send all seven left and right endpoint pairs before drawing a common fresh interpolation coordinate. The verifier supplies both eighth endpoints. Reconstruct the old left and right claims with the three high coordinates of the final upper point. Check both coordinates of both reconstructions. The high coordinates can have zero or unit components.

Run the four remaining levels separately for each group, using the existing four-layer source for the final proof. Each level projects the numerator and denominator with fresh randomness as before. Apply the ordinary terminal checks on all 28 layers, including the individual weights and denominators. Keep a wrong-raw-pair test even if the two fractions have the same value. The protocol only uses inverses in nonzero rational comparisons.

## Cost and comparison

The upper depth is 24, including three group bits. The messages consist of 14 root fields, 609 upper fields, 28 boundary fields and seven local proofs of 192 fields each. The difference is 44,016 bytes. The loop holds levels from 2²⁴ through 16 pairs, or 1,073,741,312 bytes. With eight root pairs the payload reaches 1,073,741,568 bytes before message copies and allocation overhead. Regenerating the lower proofs now requires another visit to the numerators and denominators. Measure both the fraction time and the entire process, including the [additional scalar pass](I0186-cut-forest.md). Check all changed public bytes under a separate verifier. A fixed upper width of eight is an experimental choice for these shapes.

F1152–F1163 lift the tree boundary to two raw coordinates. In F1159 two equal ratios cease to agree after interpolation. The branch comparison uses F1146 and the root comparison uses F0976. See [the formal statements](../Akita/CutFractions.lean) and [the axiom audit](../../bench/akita-opening-chain/results/cut-fractions/axioms.log).
