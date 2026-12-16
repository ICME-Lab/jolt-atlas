---
id: I0384
from: [I0296, I0383, F2068, F2070, F2616, F2617, E02735, E02736, E02737, E02740]
keywords: [linearized polynomial, Gabidulin, Frobenius, rank metric, kernel dimension, small challenge, subspace intersection, pivot coordinates]
---

# Which short words can hide a false lag?

The [channel construction](I0383-twisted-channels.md) tests an error vector using consecutive powers of the Frobenius map. Start in one field factor E of characteristic p where some discrepancy is nonzero. For a fixed vector u the false acceptance equation is

    L(c) = Σ_{i=0}^s uᵢ c^(p^i) = 0.

A false middle entry is sufficient. The leading entry can be zero. This is the linearized polynomial used in [the Gabidulin code argument in Proposition B.8](https://eccc.weizmann.ac.il/report/2014/162/download/#page=37). The powers are distinct, so the formal polynomial is nonzero and has at most p^s roots. The roots form a prime-field subspace W, giving dim W≤s.

## Counting with the sampled alphabet

The raw root bound can exceed the entire challenge alphabet. Choose any prime-field basis of E. While W is nonzero, select one coordinate nonzero on W and replace W by its intersection with that coordinate's kernel. Each step decreases the dimension. Consequently a set of at most s coordinates distinguishes every pair of roots in the original kernel. This also works with an arbitrary separating family of linear forms.

If all eligible challenges are distinct under the field projection, their count in W is bounded by the largest size of the restriction of the challenge set to any s basis coordinates. Apply this to a factor in [the split-ring analysis](I0296-orbit-projection.md), where each coefficient combines two small signed integers. The projection and the resulting counting bound need separate justification. In particular the choice of pivot set may depend on u. A sampler must control the largest such projection, independently of the pre-draw error.

For d channel groups the largest index is 2d−2. When it reaches the extension dimension, this argument alone can give no loss. For example c raised to the field size equals c everywhere.

See [F2620–F2623](../Akita/FrobeniusPivots.lean) and [axiom inspection](../../bench/akita-opening-chain/results/frobenius-pivots/axioms.log).
