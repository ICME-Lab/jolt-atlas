---
id: I0310
from: [I0001, I0039, I0119, I0230, I0253, I0266, I0298, I0303, I0304, I0306, I0309, F0431, F0434, F2131, F2136, F2143, F2155, F2156, O0099, O0122, E02472, E02474]
keywords: [right coefficient, common point, equality polynomial, base image, registration, Akita, feature factorization, matrix rank, shared columns]
---

# When can one digit product serve many layers and recipients?

The [fixed column comparison](../observations/O0122-shift-columns.md) showed two different obstacles. At a fixed radix and grouping the occupied QKV product came within 126 positions of its rank bound. But its dense image registration was at least twice the i16 matrix in the two tested layouts. Look instead at the number of distinct input actions per block. The [layer-local projections](I0253-early-inputs.md) have different points. The [final model read](I0230-single-root.md) has a common point.

## Separate the low feature axes

Take a matrix W and requests for linear forms with known coefficient tables xₛᵢⱼ. Here the index s can also name one requested model polynomial. Stack the row functions xₛᵢ of feature j for all clients and rows in the comparison. Consider a method that computes products W uₖ and then takes known linear combinations of their output coordinates. It is correct for every W exactly when

    xₛᵢⱼ = Σₖ aₛᵢₖ uₖⱼ.

Testing a single matrix entry gives necessity. The dimension of the span of the stacked rows is therefore the minimum number of common right vectors. Formation of the basis and authentication of every claimed coefficient have their own costs. See also [I0119](I0119-weight-basis.md) for how a factorization acts in the middle of column rounds.

At a common multilinear point, select a uniform set of low feature bits j and include all other variables in i. Every nonzero coefficient row is a scalar times the same vector uⱼ=eq(q,j). Apply that scalar after reconstruction. The common feature masks remain the same even when the scalars, high bits or recipients change. Directly encoding the scaled input would usually change its digits. Different permutations must be undone before applying this factorization. Distinct earlier feature points need not share it.

A single point giving rank one does not mean the model can be registered against one fixed right vector. Over all possible points the equality vectors include the whole Boolean basis. A fixed linear sketch which itself must express every such vector needs all m coordinates.

## A shared inner action

Encode the common u in radix b, separately for each base-field component. In a physical block let vᵣⱼ be the encoded weights of feature j at their actual positions for portion r. With Uⱼ the public digit polynomial the [aligned image](I0306-digit-axis.md) becomes

    A(Σᵣ Σⱼ Uⱼ vᵣⱼ) = Σⱼ Uⱼ A(Σᵣ vᵣⱼ).

This is one image per feature and block even if the block contains many layers, experts or parts of different signed copies. Every part must use exactly the same multiplier. The images are still different across blocks. Merely adding registrations with different multipliers loses information. Point-independent factors may be incorporated in the registered images after checking the coefficient bounds.

For a power-of-two radix axis with exponent weights hᵢ=2ⁱ, set

    yᵢ=b^hᵢ/(1+b^hᵢ),        C=∏ᵢ(1+b^hᵢ).

Provided all denominators are nonzero, bʲ=C eq(y,j). One ordinary evaluation at the original high point with the y coordinates appended therefore gives the integer recomposition in the field up to C. This is a specified evaluation point, with no application randomness supplied by y. A zero denominator needs a different read. Even the signed pair (1,−1) is not a scaled ordinary one-bit equality evaluation over the rationals.

## Price the surviving quantities

Flatten n rows of m entries, using R physical slots per row after expansion. One signed product with two field components occupies 4nR bytes before final padding. A dense image table takes 8DhmH bytes for H blocks of P ring positions with image rank h and ring dimension D. Write DPH=nR+δ. Their total is below 2nm exactly when

    n(2RP+4hRm) + 4hmδ < nmP.

In particular the necessary condition 2R/m+4hR/P<1 excludes whole regions of the search. Count any extra source padding as well. This is a comparison with the scalar W storage alone. The prover still needs W to perform inference and construct the fresh product. A smaller second pass does not automatically save peak storage, memory traffic or arithmetic.

Distinguish an isolated proof of the registered image equation and the [ordinary known commitment argument](I0303-derived-commitment.md). Treating them as one opening needs binding under potentially unknown companions. If instead recipients hold the image data and compute the image directly, count that per-recipient storage and work. The choice of q in the reduction must preserve its required freshness. Having a common terminal vector does not reveal that vector early.

[Theorems F2180–F2191](../Akita/CommonColumns.lean) and [axiom checks](../../bench/akita-opening-chain/results/common-columns/axioms.log) establish the factorizations, two distinct dimension statements, normalization and cost conditions. They do not prove the security of a particular combined transcript.
