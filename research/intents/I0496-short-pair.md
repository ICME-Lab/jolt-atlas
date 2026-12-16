---
id: I0496
from: [I0001, I0110, I0147, I0216, I0283, I0368, I0442, I0480, I0492, I0493, I0495, F1749, F2282, F3017, F3282, F3284, F3363, O0205, O0207, E03525, E03526, E03527, E03528]
keywords: [exact rounding, 24-bit division, stride 255, collision kernel, ordered residue pair, Gaussian remainder, signed Akita word]
---

# How many 24-bit pairs fit in three ordinary range words?

The [40-bit pair](I0480-guarded-pair.md) has two independent high digits. At 24 bits they disappear. For both the [state](I0147-residual-product.md) and [rotary](I0493-rotary-rectangle.md) remainder use D=2²⁴ and B=65536. Bind a middle word y and form two virtual words x,z. First try

    r = x + 255y,    t = y + 255z,    x,y,z ∈ [0,B).

Every represented pair lies in [0,D)², including both upper endpoints D−256. Given integer r,t, intersect the word for y with

    r−65535 ≤ 255y ≤ r,    t−255·65535 ≤ y ≤ t,    y ≡ t mod 255.

Use the least such y for counting. For the reverse implication lift the equations inside the existing arithmetic bounds. A grid of field values on its own does not give those bounds.

## Exact failure count

There are B³=D² possible triples, so any collision implies a hole. A shift preserving both coordinates is k(255²,−255,1). For two valid triples |k|≤1. The shift with k=1 applies precisely to [0,511) × [255,65536) × [0,65535). Remove this box. The remaining triples have the same image and the map is injective there. Thus the number of missing pairs is exactly

    511·65281·65535 = 2186155261185.

This is about 0.77668% under a uniform distribution. [F3365–F3369](../Akita/ShortPair.lean) and [the axiom report](../../bench/akita-opening-chain/results/short-pair/axioms.log) cover the interval test, rescue, collision count and tag separation.

## Options at misses

As a direct escape set the effective y to zero. Supply a byte a, a digit 0≤c<255 and a bit e. Use r=x+65536a and t=c+255z+65536e. The two right intervals cover [0,D) and both stay inside it. A public directory changes the y coefficient or one may require the zero slot via [a singleton](I0480-guarded-pair.md). Include that check wherever the actual value is used.

Another option swaps roles at selected pairs. In terms of an orientation M in {0,1}, form X=r−(255−254M)y and Z=t−(1+254M)y. Test X against the ordinary word and Z against 255 times the word when M=0, with the roles reversed when M=1. Keep the coefficients of r,t constant for both orientations. On base-field sources a fixed nonbase label distinguishes the two alphabets by F3369. For general extension sources consider the two full tag draws of [I0368](I0368-tuple-classes.md). Retain clear escape semantics for cells where both orientations fail. A compressed mask still affects the y projection.

[O0208](../observations/O0208-short-pair.md) measures the holes and the amount of data a sparse fallback can require. Consider what other admissible shifts might eliminate the need to disclose exact residues.

[Four cyclic strips](I0538-five-strips.md) cover every hole with two public bits beside the position and a class on the second test. The same kernel count handles long collision chains with unequal slopes. [Ten replays](../observations/O0247-five-strips.md) show how the narrower choices can lose the sharing advantage.
