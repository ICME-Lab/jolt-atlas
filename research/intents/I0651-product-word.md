---
id: I0651
from: [I0482, I0554, I0609, I0612, I0623, I0625, I0649, F4256, F4258, F4259, F4260, F4266, O0331, O0333, E04641, E04642]
keywords: [Gated DeltaNet, innovation, SiLU, asymmetric quantization, shifted word, value gain, clipping, exponent window, query radius]
---

# Can one uncalibrated word per value replace all the column factors?

The [all-head schedule](I0649-delta-scale.md) uses v=16·V, |V|≤4096. The [feedback](../Akita/KeyWindow.lean) only needs |v|≤65536. It can use 16 as a bound parameter throughout even if v is odd. At scale 3072 choose a single ordinary word q and v=q−1024. With half ties up, SiLU(x)≥−1/3 protects the low end analytically. The positive side clips at v=64511. The discharge of a range check on q leaves the same virtual drive after a fixed translation. The identity v=16·V no longer needs testing. No data fit enters this rule. A complete decoder would still need a proof of the SiLU quantizer and its input.

Fix the physical scale G=3, value units 1/3072, all multipliers aᵢ=1 and W=5. The same read denominator 512sR·3072 applies to three proposed functions at R=512. Compare v=16·clip(RN(192x),±4096), v=2·clip(RN(1536x),−32768,32767) and v=clip(RN(3072x),−1024,64511), where x is the post-convolution SiLU. Measure clipping separately from rounding. A fourth variant spends the unused column budget on R=896. All reuse the previous clocks, keys and gates.

Also try the common-scale fit of the first plan. For the integer-divisor W=5 route use [the earlier fixed-resolution control](../observations/O0331-key-window.md) on the full decoder. Hold both key and query at coarse precision by rounding at one quarter the radius and multiplying by four. Refine only the key. Finally refine both. With realized drives changing across layers this is a paired intervention, not an additive error decomposition. Compare all histories at all positions, with the original floating interface boundaries.
