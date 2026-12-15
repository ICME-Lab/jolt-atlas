---
id: O0093
from: [I0245, O0092, F1619, F1620, F1621, F1622, F1623, F1624, E02025]
keywords: [fraction tree, projection rank, normalized leaf, routed gate, up projection, shared input]
---

# Different shifts obstruct the shared gate and up vector

On the [actual site inventory](../../bench/akita-opening-chain/results/virtual-low/sites.csv), the two routed layers 1 and 3 need lifts (16,32) and (32,8) in gate and up order. Their determinant is −896. Among 276 pairs of routed layers 224 have nonzero determinant modulo 2⁶⁴−59. Thus the two columns of raw product coefficients cannot have the form of one shared layer vector times two role constants. Splitting the gate and up into two separate banks would add 15 dense vectors per slot, 6,039,797,760 bytes for 24 slots in the [current representation](../intents/I0230-single-root.md).

The [normalized tree](../Akita/NormalizedLeaf.lean) instead scales both coordinates of a fraction by the same inverse lift. For an occurrence with scale t its new denominator is t⁻¹(z+bG)−h−Z. Thus Z enters with coefficient −1 for every lift. The numerator is public but may differ from one. Scale padding (0,1) by one. The weighted terminal projects all raw products with their original weights. F1619–F1623 cover arbitrary binary shapes and repeated leaves. The [axiom list](../../bench/akita-opening-chain/results/normalized-leaf/axioms.log) uses standard Lean axioms.

Run [check.py](../../bench/akita-opening-chain/research/normalized-leaf/check.py) with Python and assertions. The [test](../../bench/akita-opening-chain/results/normalized-leaf/check.log) used one synthetic scalar per site with the actual scales, 104 padding leaves and 373 distinct low words. All 511 internal joins agreed up to the product of leaf factors. Sixteen challenges chosen to hit poles gave zero denominators in both trees. The weighted endpoint recovered the raw product claim. The test does not measure full lookup proving or establish that all constant-numerator optimizations survive.
