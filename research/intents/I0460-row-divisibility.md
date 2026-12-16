---
id: I0460
from: [I0001, I0087, I0093, I0146, I0147, I0165, I0268, I0443, I0458, F0058, F0225, F0333, F3019, F3138, O0005, E00925, E03257, E03258, E03260, E03261, E03267, E03269, E03270, E03272, E03273]
keywords: [row divisibility, polynomial filters, conditional difference, variable denominator, virtual quotient, binary challenge, RMSNorm, residual stream, Akita]
---

# Can one small integer projection certify integrality with a different denominator on every row?

[The early proposal for V](I0087-divisibility.md) used one power of two throughout. Directly multiplying all the denominators to clear fractions before lifting can exceed the proof characteristic even on small tables. Consider a fixed matrix over the proof field of prime order p, with

    tᵢ Rᵢⱼ = Wᵢⱼ (mod p).

Require the positive integers tᵢ nonzero modulo p and the actual integer Wᵢⱼ to be authenticated before the test. The matrix may be virtual. The question concerns tᵢ dividing Wᵢⱼ over the integers. The test does not establish the field identities, uniqueness of a rounding rule, binding or integrality of its own inputs.

## Subtract only on an offending row

After binding the matrix, draw independent b-bit polynomials Fᵢ and Gⱼ. Ask for 2b−1 integers of absolute value at most K giving the coefficients of

    A = Σᵢⱼ Fᵢ Gⱼ Rᵢⱼ (mod p).

If any division is false, fix one such row i before sampling. Cancel common factors of its numerators and denominator to obtain v and r with a prime q dividing r and some vⱼ nonzero modulo q. The participants need no primes or gcd witnesses for this argument. Let V=Σⱼ vⱼ Gⱼ. With all other column choices fixed, at most one choice of Gⱼ kills V modulo q.

Suppose V survives. With the other row filters fixed, two passing choices u,w of Fᵢ could use completely different short answers a,d. Subtract. Every other row disappears before the lift. Now

    r(a−d) = (u−w)V (mod p).
    2Kr + b Σⱼ |vⱼ| < p

suffices to lift every coefficient. Reducing this equality modulo q forces u=w, since the polynomial ring over the prime field has no zero divisors and the binary encoding is injective. This includes powers of two, composite tᵢ, unrelated odd factors and arbitrarily repeated factors. [F3150–F3158](../Akita/RowDivisibility.lean) establish the local steps with [checked axioms](../../bench/akita-opening-chain/results/row-divisibility/axioms.log).

## A reason to revisit the old idea

For a [v16](I0443-virtual-swiglu.md) post-attention input let B=65536, cⱼ in {1,2,4,8}, d=1+floor(√(4S+4295)), t=floor(2²⁸/d). For positive t let

    Wⱼ = (B/cⱼ)Hⱼ + δⱼ,    −B/(2cⱼ) ≤ δⱼ < B/(2cⱼ).

If t divides W, the state R=W/t has exactly the desired H under nearest rounding with ties up. The skip and energy can read R in the field. The prior update then needs only its original unscaled lift. For a verified ‖H/c‖₂ ≤ 2064 in width 1024, the triangle inequality gives ‖W‖₂ ≤ B(2064+16) and hence ‖W‖₁ ≤ 4362076160. The sum of squares still needs its own lift against t²S. Resolve the zero reciprocal by a deterministic alternative with an honest representation for the original state. A short input to a PCS alone does not prove any of the required intervals.

For rows with mass bound Aᵢ, a sufficient honest K is b Σᵢ floor(Aᵢ/tᵢ). Group by magnitude if needed to keep 2Ktᵢ+bAᵢ < p. Only one fixed bad row needs to be detected when every group must pass. Verify each coefficient identity by a fresh evaluation after binding the integers, paying separately for the evaluation error, the reductions to authenticated sources and the transcript. The two directions at the evaluation separate but generally differ from equality weights.

## Current assessment

The projection can remove an early quotient when another representation of its numerator is available. [The previous Q10 state layout](I0147-residual-product.md) already carries signed low words with [sparse corrections](../observations/O0005-high.md). At a 16-bit normalization shift, replacing the low state by δ can leave exactly the same dense word count. Count corrections, extra projections and the effect on the actual opening. A changed integer function that shares a single normalized and skip row is also worth testing against this exact alternative.

[Tiny controls and archived row energies](../observations/O0182-filter-eval.md) make the dense cost visible. At the estimated state sizes direct evaluation costs billions of additions. Retain the [adaptive bound](I0461-filter-count.md) and the [fresh-point projection](I0462-filter-eval.md) as a general option. Defer the residual version while the old sparse representation needs the same number of dense low words.
