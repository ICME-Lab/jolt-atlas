---
id: I0410
from: [I0111, I0306, I0308, I0310, I0311, I0406, I0408, F2128, F2170, F2180, F2183, F2188, F2727, O0135, E02825, E02827, E02828, E02829, E02836]
keywords: [common mask, equality polynomial, arbitrary partition, signed mass, even radix, asymmetric box, variable order]
---

# When can the proof choose a different order without changing the model?

The [Q10 and mixed-grid scans](../observations/O0135-digit-budget.md) found that contiguous columns used more signed range. A model's order of multiplication and the order of variables in its final evaluation play different roles. Suppose a reduction has already specified a single point r in all original variables. Fix a bijection e from a disjoint union of two bit sets I and J to those variables. For a coefficient array W indexed by Boolean assignments, form W′(a,b) by joining assignments over I and J using e. Then

    W(r) = Σₐ eq(rᵢ,a) Σᵦ W′(a,b) eq(rⱼ,b).

Thus any fixed set of bit positions can provide the common right vector for the [registered action](I0310-common-columns.md). At a given point all groups use the same ordering. This operation alone cannot replace a collection of earlier projection claims that still have different coefficients. Make the permutation and its interpretation part of registration.

## Use the actual public digits

For B = 2c and n places let S be the sum of 1,B,…,Bⁿ⁻¹. Consecutive signed digits from −c to c−1 cover the interval [−cS,(c−1)S]. Extract a digit by taking q = floor((x+c)/B) and retaining x − Bq. This includes every centered residue of the field of order 2⁶⁴ − 59 for (B,n) = (24,14) and (20,15).

For any signed weight digits w and independent public digits u in that interval per place, write L = Σ|w| and s = Σw. Replacing u by the odd values 2u+1 shows that

    max |Σ w u| = ((2c−1)L + |s|)/2.

Both endpoints are attained by choosing each digit's endpoint according to the sign of its weight. The formula also equals (c−1)(P+N)+max(P,N) with P the positive mass and N the negative magnitude. It is monotone in each, so a degree containing all weight places bounds every edge degree of the [convolution](I0306-digit-axis.md). At such a degree different pairs of weight place and column address different public digits. Ignoring relations between actual digits yields a sufficient bound. The two sides of the bound are symmetric in the sense that we use 32767 for both sign limits.

[F2731–F2734](../Akita/MassAxes.lean) and [axioms](../../bench/akita-opening-chain/results/mass-axes/axioms.log) cover the factorization, exact independent interval test and digit existence. This test improves the range of a fixed representation. A global optimizer for the stricter [symmetric budget](I0409-mass-prices.md) need not be optimal when signed imbalance is also charged.
