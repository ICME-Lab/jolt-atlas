---
id: I0370
from: [I0001, I0154, I0159, I0169, I0175, I0186, I0192, I0256, I0266, I0367, I0368, I0369, F0732, F0734, F0784, F1140, F2535, F2544, F2550, E02693, E02694]
keywords: [frequency classes, repeat axis, step function, dyadic padding, weighted sumcheck, product tree, low-bit order]
---

# Can an ordinary product reduction reuse all copies of one bucket?

For a [class of frequency j](I0367-frequency-classes.md) take a chunk of 2^a rows. Lay out 2^b copies with the row bits low, where b is the least nonnegative integer with 2^b≥j. The initial j copies contain the same factors. The others contain ones. Omit j=0 from this expanded tree. Align all rectangles as disjoint dyadic subcubes. The complete product in a rectangle raises its row product to j even if a factor is zero. The sum of rectangle lengths is less than 2N for positive total mass N. An outer power-of-two pad is still necessary.

## How the prover can keep a compressed state

In a bottom-up tree, a height h≤a subtree sees a usual product of 2^h consecutive rows in an active copy and one in a pad. Form it once. At height h>a write B=2^(h−a). At copy-block address q, the exponent of the full row product is min(B,max(0,j−Bq)). At most one address between the constant left and right pieces is exceptional.

In the proof descent use [quadratic equality rounds](I0154-weighted-rounds.md) with the low remaining bits first inside each layer. While the first coordinates are row coordinates, the active copies agree as arrays and the inactive copies stay constant under interpolation. Their two weights are public. As soon as the round reaches the repeat coordinates, both child arrays have a common boundary. Replacing adjacent pairs by multiplication, interpolation or even an arbitrary function preserves this description. A gate sum after one affine substitution uses at most three products, weighted by strict left mass, equality mass and strict right mass. The three masses at successively halved addresses can be cached in one high-to-low sweep. No field division is necessary, including at Boolean challenges.

These arguments concern a complete aligned rectangle. The ordinary dense reduction still defines every message. One must include contributions crossing rectangles, the two trial points, wiring of the resulting linear forms and authentication of the physical rows. A different layout splits the frequency too, to fit exactly N active leaves and remove even the internal boundary. The occurrence tree itself still costs work proportional to N.

See [F2551–F2555](../Akita/RepeatBlocks.lean) and the [axiom inspection](../../bench/akita-opening-chain/results/repeat-blocks/axioms.log).
