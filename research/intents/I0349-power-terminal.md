---
id: I0349
from: [I0001, I0144, I0150, I0194, I0266, I0268, I0284, I0285, I0286, I0328, I0337, I0338, I0346, I0347, I0348, F0652, F1227, F1942, F1957, F2372, F2374, F2422, F2426, F2427, F2433, E02608, E02612, E02614, E02616]
keywords: [weighted attention, signed rounding, physical read, output projection, unit scale, GQA, public mask, Akita]
---

# Does the shared variable bound leave another nonlinear value reduction?

Let Eᵢⱼ be the exact attention label, zero off the live mask. Write Zᵢ=ΣⱼEᵢⱼ and Nᵢc=ΣⱼEᵢⱼ Vⱼc. Use the [single rounded key](I0347-power-round.md) with low digit dᵢ. At a channel terminal suppose the coefficient on 2xᵢc factors as Aᵢ b_c. Neither factor needs to have unit mass. Put M=Σ b_c, V′ⱼ=Σ b_c Vⱼc and o′ᵢ=Σ b_c oᵢc.

## Order of reductions

1. Bind all channel and row sources. Run the [comparison](I0346-power-lookup.md) with the true Z implied by these sources. Fix the key read X=Σ Aᵢ b_c (2xᵢc) and the parity claim P=Σ Aᵢ M εᵢ. Reduce both powers and P to [the small digit proof](I0348-power-rows.md) before its affine challenges.
2. At the input of that proof fix D=Σ (ξᵢ dᵢ+τᵢ hᵢ), where hᵢ=(Zᵢ−1−dᵢ)/W. Use fresh η to combine X+P and D. An incorrect scalar survives with probability at most 1/q given a correct parity claim and exact downstream checks. Alternatively retain two independent directions in the later affine check. A fixed sum without independent weights could cancel errors.
3. The two terms below give the same X+P+η D. The second term reads the original low digits. The first uses one direction on the original exponential lookup. Bind its scalar before projecting that lookup. Do not select E, the row digits or the output after these projections.

        Σᵢⱼ Eᵢⱼ [Aᵢ (M+2(V′ⱼ−o′ᵢ)) + η τᵢ/W]
        + η Σᵢ [ξᵢ dᵢ − τᵢ (1+dᵢ)/W].

## The surviving products

[F2435–F2439](../Akita/PowerTerminal.lean) reuse the [Q10 value projection](I0144-quotient.md) and the [physical transpose](I0338-union-terminal.md). At the common occurrence terminal, mark and displacement terms stay explicit. The coefficient on V′ is the sum of public contributions of the form 2ρA times the numerator mask. The coefficient on o′ is a negative public row sum. There is no private interval scale multiplying either variable. A quadratic query-key reduction and the [row power product](I0348-power-rows.md) still remain. The unit-scale result assumes public or independently verified masks and head grouping. A dense or private mask can require further work.

Sharing a physical projection requires the same b within its group. Sums of rank-one masks can use this identity term by term and need additional reads. The formula covers direct gaps with no low split. Other encodings may add terms. These results specify exact endpoint identities and one conditional scalar test. The mask costs, integer caps, maximum argument, product and fraction reductions, commitment openings and transcript security are distinct obligations.
