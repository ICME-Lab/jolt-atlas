---
id: I0307
from: [I0001, I0266, I0296, I0298, I0303, I0306, F1891, F2131, F2152, F2153, F2154, F2155, F2160, E02458, E02459, E02461, E02462]
keywords: [Krylov space, shift rank, negacyclic ring, packed product, low-bit weights, linear decoder, eigenvalue, shared input]
---

# How many coefficients must a shared radix shift occupy?

The [aligned product](I0306-digit-axis.md) pads each row with e−1 additional coefficients when the input has e digits. A wrapped high power gives a counterexample to direct evaluation. Could mixing the weight encodings and the output decoders across many rows avoid paying for that space repeatedly?

## A bound on the actual columns

Fix a vector space V of dimension D over a field, a linear shift S, a radix b and a joint linear read L. Let A be the span of the encoded columns vⱼ. Require for each column and each input digit index 0≤i<e that

    L(Sⁱ vⱼ) = bⁱ L(vⱼ).

In a linear product claim this is the result of selecting just feature j with a one at digit i. If the admissible inputs cannot isolate those coefficients, justify the identity on their span or use a different bound. No linearity of the weight encoder is required. Put a=dim A, t=dim L(A) and f=dim ker(S−bI). Then

    a + (e−1)t ≤ D + (e−1)f.

Indeed the equations extend by linearity to A. For e≥2 let P=S−bI and enlarge A to A′=A+SA. The same equations hold on A′ through one fewer power. The kernel of L on A′ contains PA, whose dimension is at least a−f. The range of L on A′ contains L(A). The dimension of A′ is therefore at least a+t−f. Repeat for e−1 steps. This argument allows growth of the observable rank along the way.

If Sᴿ=−I and bᴿ+1≠0 then f=0. This includes exact signed arithmetic interpreted over the rationals for a positive integer radix. The test in a finite field has to use that field. A split algebra by itself does not invalidate the argument. Singular shifts can behave differently, as witnessed by S=I and b=1.

## Consequences and limits

Suppose s rows share the same input digits. If the encoded columns span sd dimensions and the decoded columns span s, a common shift requires at least s(d+e−1) scalar positions. The stride construction attains this when the ring fits the intervals exactly. Neither mixing the rows in advance nor reading them together changes the bound under the hypotheses. Neither rank is guaranteed by a width label. In particular each rank is at most the number of columns.

With row-dependent depths dᵢ, start the weight digits for row i at the sum of earlier lengths dⱼ+e−1 and shift by one coefficient. When the sum of lengths is at most D, each product stays in its interval even if the intervals have different lengths. If a=Σᵢdᵢ and t=s, this attains the lower bound before any final padding. Charge the changed evaluation masks and any different signed magnitude constraints.

For the weaker one-output question allow arbitrary actions by field multiplication. Let two encoder spans A and B lie in a degree-D field extension. A nonzero linear scalar read h makes h(xy) a nondegenerate pairing. If this pairing factors as l(x)r(y) on A by B, the kernel of l on A maps injectively into the annihilator of B. Thus dim A + dim B ≤ D+1. The [earlier row-orbit obstruction](I0298-rotated-masks.md) involves a different resource, the state for all possible future challenges.

[Theorems F2161–F2169](../Akita/ShiftRank.lean) and [axiom checks](../../bench/akita-opening-chain/results/shift-rank/axioms.log) cover both bounds. These are constraints on the representation inside a specific multiplication procedure. They leave open nongeometric input actions, nonlinear recovery, shared constraints on the possible inputs and representations with different ranks. They give no lower bound on all Akita proofs.
