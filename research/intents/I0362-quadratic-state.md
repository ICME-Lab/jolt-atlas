---
id: I0362
from: [I0001, I0010, I0012, I0013, I0039, I0040, I0048, I0049, I0051, I0266, I0296, I0298, I0312, I0361, F0005, F0006, F0009, F0010, F0011, F0040, F2071, F2192, F2499, F2500, F2501, F2503, E02652, E02653, E02654, E02655, E02658]
keywords: [Akita Fold, Gram matrix, simultaneous challenges, short inputs, collision bound, retained state, quadratic form, rejection]
---

# How much state is needed to answer a quadratic query after Fold?

The [three-branch argument](I0361-quadratic-forks.md) needs a response equation with prescribed quadratic coefficients on coordinate lines. For the natural honest construction take a common bilinear form B and signed sources xᵢ. Set

    z(c)=Σᵢ cᵢ xᵢ,  P(c)=B(z(c),z(c)),
    Dᵢ=B(xᵢ,xᵢ),  Gᵢⱼ=B(xᵢ,xⱼ)+B(xⱼ,xᵢ).

The challenge set C lies in a commutative ring. Distinct symbols have unit differences as in [I0296](I0296-orbit-projection.md). Count over the full product of the allowed coordinate sets with a common alphabet. The xᵢ can come from any specified set. Include every item of information that will still be used to answer P, including any source from which the answer can be recomputed.

## What survives resampling?

Suppose two sources give the same P on strictly more than 2/|C| of the grid. Fix coordinate i. At two agreeing points that differ only at i by δ, the divided difference of each P is

    Σⱼ cⱼ Gᵢⱼ + δ Dᵢ.

The three-point count gives two distinct such differences at the same base point. Their difference forces the two Dᵢ to agree. At most 1/|C| of the whole grid can belong to the agreement set yet have no neighbor within it at this coordinate. Therefore the two linear functions Σⱼ cⱼ Gᵢⱼ agree at a fraction strictly greater than 1/|C|. The [linear collision bound](../Akita/Fold.lean) identifies the whole row, even when the ring has zero divisors.

Conversely P is the sum of cᵢ²Dᵢ and cᵢcⱼGᵢⱼ for i<j. If 2 is a unit then G alone also suffices since it gives 2P by a double contraction. Any exact answer scheme must distinguish every attainable G when the good sets of any two inputs overlap by more than 2/|C|. For example, acceptance above 1/2+1/|C| on each input suffices. This condition concerns the common challenge grid. It should not be inferred just from the chance of a successful nonce search.

## Independent low-bit entries

Take m blocks with two m-coordinate panels. In block i put an arbitrary short digit aᵢⱼ for j<i in the first panel and zero elsewhere. The second panel is the public i-th coordinate vector. Let B take the dot product of the first panel of its left input with the second of its right input. All Dᵢ are zero and Gᵢⱼ=aᵢⱼ for j<i. Thus an injectively embedded alphabet A requires at least

    |A|^(m(m−1)/2)

different retained states. This is exact for this family because the triangle suffices. Even binary coefficients attain one bit per pair. In a negacyclic ring of degree S, if arbitrary binary coefficient vectors can occur as one digit, each pair contributes S bits. The example uses no large challenge-dependent input digits.

## Decision

The theorem does not imply that every LLM computation attains this bound. Fixed weights, shared keys, correlated inputs, restricted masks, adaptive messages or additional reductions can change the question. A computationally binding digest also need not identify the whole matrix information-theoretically. The example rules out assuming that a simultaneous quadratic response costs only one partial per diagonal simply because the source entries are short. A viable use in causal attention needs exploitable structure in the actual masks and a full accounting of the ring coefficients retained for application tests.

See [F2504–F2510](../Akita/QuadraticState.lean) and the [axiom inspection](../../bench/akita-opening-chain/results/quadratic-state/axioms.log).

The same [collision threshold verifies reported moments](I0520-wide-gram.md) by pairing rows with public coordinate vectors. A common quadratic challenge works across arbitrarily many rows with one fresh linear mixture.
