---
id: I0470
from: [I0001, I0146, I0147, I0161, I0178, I0192, I0268, I0432, I0468, I0469, F0058, F0674, F1749, F3200, F3201, F3202, F3211, F3212, O0005, O0186, E03338, E03339, E03340, E03341, E03342]
keywords: [Q10, guarded division, auxiliary prime, normalization, sparse edges, RMSNorm, Akita, weak opening, overlapping digits]
---

# Can ordinary range products recover the original normalization with no table labels?

Use the [Q10 state](I0147-residual-product.md) and signed [source order](I0161-state-words.md). Take B=65536, D=2²⁴, h=floor(√(4S+4295)), σ=floor((2³¹+h)/(2h)), N=Xσg+D/2 and Y=floor(N/D). Keep the check on X low, public corrections and the row energy proof. The old three remaining reads check Y low, the high part of the residual and a scaled byte. [Dyadic recovery](I0469-dyadic-lift.md) combines the last three into a unary read and a label. A weighted label may be expensive if Y has several consumers. Can we obtain two ordinary unweighted reads?

## Substitute an odd divisor inside a guard interval

Require |X|≤2²³ and |g|≤196608. The second limit holds for the inspected checkpoint. A wider gain contract requires its own arithmetic. Since h≥2|X|, one has |Xσ|≤2²⁹+2²². This gives |N|<2⁴⁷ and signed 16-bit floor(N/2³²). For the guarded variant take

    m = 239,  q = mD−3 = 4009754621,  M = 33|g|+2,
    C = floor((mD−6M−B)/(B−1)),  L = (B−1)C+B.

The early source still consists of three signed words per coordinate. Write Y=Y₀+B yₕ with public |yₕ|≤127. At an ordinary position read a stored H and a virtual l defined by

    mN−qY = 3M + C H + l,         0≤H,l<B.

H is shifted by B/2 for signed storage. The [overlap lemma](../Akita/IntervalStride.lean) makes the right hand side cover [3M,3M+L), a subset of [3M,mD−3M). At this point Y₀ is only a field value.

Use [weak divisibility](I0468-weak-division.md) with the independently bounded integer

    A = mN − q B yₕ − (3M+CH+l).

The integer lift yields an actual Y₀=A/q, hence Y as an integer. Even a noncanonical split must now give |Y|≤M by the bound on N and the guarded interval. Subtracting 3Y leaves 0≤m(N−DY)<mD. Thus Y is the original quotient. Only the recombined Y is available to consumers.

## Edge sites and the whole word

At any position marked in a directory fixed before challenges, reveal a byte a in [0,256). The two reads become Y₀+B/2 and b=N−DY−Ba, both in [0,B). Their bounds give an independent integer lift of this equation. In the weak argument for the full word take A=qY₀ there. This works even when ordinary and marked positions share a ring word. A malicious directory may mark more positions but cannot bypass the quotient rule through this choice. Marking every position is a completeness option if the honest Y₀ fits. The unused H at these positions has no semantic consumer. All other padding in a word with live ordinary positions still needs an equation with a verified bound. Whole unrelated words need not participate.

Both adjusted numerators are smaller than 2⁵⁷. The [screened envelope](../observations/O0186-weak-division.md) gives 102·2⁵⁷+2³²·134479359<P. Verify that envelope or recompute it on the actual source and schedule. The prime has q≡5 mod 8 and exceeds 102². [F3213–F3221](../Akita/GuardedNorm.lean) establish primality, numerical room, the sharpened scale bound, coverage, integer implications, edge arithmetic and the alternative stride rule. See the [axiom audit](../../bench/akita-opening-chain/results/guarded-norm/axioms.log). The normalizer still depends on the first-field constraints, extraction and consistency of the packed word.

## Reaching the opening

A binary product tree rounded up to four leaves per site loses the benefit. Use a triple product at the site with individual multilinear inputs and a degree-four sumcheck including the equality factor. Alternatively combine three separate trees. Each regular terminal is linear in X,Y,H and constants. The coefficient of H uses the known channel factor C and the coefficient of X uses the row scale and gain. Each edge changes these coefficients only at one public address. Add the sparse differences to the [last scalar products](I0192-stage-product.md). Fold the mask by address, price its evaluation for the verifier and pay for the extra messages, public directory and actual tree shape. The signed word count is unchanged.

## A second policy

If changing the arithmetic is acceptable, use J=4294639621 and σ′=round(64J/h). Compute N′=Xσ′g+floor(J/2) and Y′=floor(N′/J). Since |Xσ′|≤32J+2²², the original gain bound here implies |N′|<2⁵⁵. Stride 65531 on two B-ary words covers [0,J) without edges. The independent adjusted numerator is below 2⁵⁷ with the same high-correction bound. Recompute the actual inference trajectory and score it separately.

[O0187](../observations/O0187-guarded-norm.md) measures the exact and altered variants at identical old states. The sparse exact option supplies a control for the next question. A smaller prime may remove the stored remainder altogether if the coefficient is accurate enough.
