---
id: I0293
from: [I0001, I0144, I0149, I0172, I0254, I0265, I0266, I0290, I0291, I0292, F2017, F2027, F2030, F2032, F2039, F2043, O0101, O0116, E02383, E02384, E02385]
keywords: [Q10, plateau, histogram width, aligned tiles, clipping, signed byte, catalog geometry, witness length, Akita]
---

# Which short code changes what the Akita prover actually has to do?

Use the three [short gap encodings](I0291-tiled-plateau.md) on the full set of prior Q10 examples. Keep the observed gap bound separate from a model-wide certificate. Compare all causal cells and require agreement with the old per-head controls. How often does an extra tie occur? Do tiles consisting entirely of marks attain the inclusive bound? How wide are the residual counts in each window once the known marker bin is excluded?

For a natural count m and 256 choices, compare a low byte with positive overflow at ⌊m/256⌋ copies against an interval ending at the window maximum U with [deficits](I0292-deficit-lookup.md) at ⌊(U−m)/256⌋ copies. Include a wider dense fallback and charge the cap. Test the endpoint pairs in every clipped bin independently of the Q10 inputs. Do not infer empirical clipped multiplicities from those synthetic bounds.

## Shape comparison

Use 448 heads and the padded mirror including its tail. Hold fixed the worst recorded Q10 gap of 761179291. Compare the byte and nine-bit methods with the [ordinary reflected digit](I0290-reverse-quotient.md) over radices from 2²⁰ down to 2¹⁵. Use the 2¹⁶ radix as a 16-bit control. For clipped attention use the 40-head shape at one and 24 slots, full coverage of 0 through 1072693504 and five widths.

Charge the full ordinary residual table at sufficient width for the entire number of real pairs, using no observed count cap. Keep the exceptional residual separate at the prescribed count. Translate b to a disjoint interval and count a disclosed field vector there separately. The Q10 tiled cases use the two range checks per 128 positions, the clipped cases one per 256 positions. Compare the raw dimensions of one common commitment for the early inputs. The ideal packed shapes omit any alignment between the logical components beyond the mirror itself. They do not charge a complete reduction from multiple reads to one point.

Use [the existing signed planner](../../bench/akita-opening-chain/research/packed-trace/README.md) to change the number of address variables and the number of polynomials. Report the separate minima in source storage, inner digits, first and recursive witness and communication. Treat this as a comparison of the input to a commitment. It does not price the rational reductions, the score transpose, extra range occurrences, software layouts or an actual prover. Realized proof time is a separate question.
