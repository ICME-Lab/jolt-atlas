---
id: I0747
from: [I0181, I0187, I0209, I0643, I0745, I0746, F1063, F1433, F1439, F1440, F4413, E05315, E05316]
keywords: [local slopes, factored offset, signed histogram, sparse correction, high-coordinate sumcheck]
---

# Can one weighted vector and local counts share one signed high axis?

The signed table in I0745 scales as eight 16-bit limbs per key per slab. Revisit [I0209](I0209-local-slopes.md). For a dictionary of D keys fix one aggregate C of the weighted coefficients and a two-limb count mᵢ per slab. Let the offset on slab i be λ eq(t,i) with fresh high coordinates t. The fixed, unshifted label sum uses C only. The common reciprocal sum uses C + Σᵢ λ eq(t,i) mᵢ. The offered leaf numerator increases by the offset on its real slab, with no offset on neutral padding. Require nonzero root denominators. Add the unscaled ratios by the ordinary paired tree operation. This can be done even in the top of a cut forest.

For any wrong membership, select the count coefficient at a fixed offending slab. The true number of that missing key in that slab is positive and strictly below the characteristic. With valid membership and a wrong label read select the aggregate coefficient instead. F1434–F1438 give a nonzero rational witness on support of size at most local size plus D. Off the roots of its cleared polynomial, either the constant is nonzero or the offset coefficient vector is nonzero. In the latter case use F1063 to miss any fixed nonzero entry with cost at most k and then charge one field unit for λ. When only the constant is nonzero no λ succeeds. Require all claimed data before the draw. In particular a proof of the global weighted vector alone does not fix the offset coefficients.

## A single signed layout

Use 2ᵏ rows of two short limbs per dictionary key. Reserve four rows for C. Each reserved row contains two out of eight centered limbs. No live slab uses a reserved row. Treat all unused ordinary rows as empty slabs, including their committed count columns in the test. The honest centered encoding of an empty count is the pair (−32768,−32768). At the low address endpoint form the joint claim on the two columns with a coefficient of the following form on each limb.

    a eq(t,i) + Σⱼ∈reserved (bⱼ − a eq(t,j)) [i=j]

The bⱼ encode the correct positional and extension weights of the C read. Carry the centering terms. Use a degree-two sumcheck on i. At the fresh terminal point y the first term costs the product of k pairwise equality factors. The four corrections cost four equality evaluations. One signed read of two limbs at the same point suffices. The reciprocal and label operands still require authentication. Binding the high-axis sumcheck, the actual integer key address and the column values to the rest of the proof remains necessary.

For the reflected 8192-position request, 144 complete slabs, one diagonal and four reserved rows occupy 149 out of 256 positions. At 2¹⁷ keys this fits 2²⁶ signed words, the same size as the existing 1024-slot combined late group. This comparison is for attention alone. Gate needs a different cover and cannot occupy the same space without further work.
