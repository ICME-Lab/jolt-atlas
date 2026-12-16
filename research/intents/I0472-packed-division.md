---
id: I0472
from: [I0048, I0049, I0051, I0296, I0468, I0469, I0470, I0471, F0049, F2071, F3196, F3197, F3199, F3200, F3211, F3219, F3221, F3222, F3223, F3233, O0186, O0188, E03325, E03329, E03332, E03355, E03356, E03357]
keywords: [Akita, coefficient packing, weak extraction, negacyclic convolution, signed rotation, secondary field, ambient unit, recomposition, divisibility]
---

# Can a weak opening give the needed integer divisibility without the actual fork pair?

The [first lift](I0468-weak-division.md) assumed consistent integer products in two characteristics. A weak opening under [Akita Definition 10.22](https://opencryptology.org/2026/1983/text) supplies a unit multiplier with bounds, which can be weaker information than the challenge pair used in the proof of Theorem 10.31. Use the weaker premise and work in the full ambient ring. Keep the physical word boundary explicit.

## One source and two equalities

Use n=2ᵈ⁺² and Rₘ=(ℤ/m)[X]/(Xⁿ+1). Write [v]ₘ for the image of an integer coefficient vector. On one word suppose

    [α]ₚ U = [Z]ₚ,      q U = [A]ₚ.

Assume α≠0, ‖α‖₁≤κ, ‖Z‖∞≤B, ‖A‖∞≤T. U is a ring element without a coefficient bound. In particular it can be the scalar recomposition Σⱼ bʲUⱼ of aligned source digits. A common multiplier, with [α]ₚUⱼ=[Zⱼ]ₚ and each coefficient of Zⱼ at most L in absolute value, gives B=LΣⱼ bʲ. F3242 gives this for arbitrary integer weights. Check the [response layout](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-cpu-backend/src/opaque/fold.rs#L318-L344) and [common challenge](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-cpu-backend/src/sources/poly_helpers/decompose_fold_partitioned.rs#L411-L493) for the selected backend and encoding.

- Form v by integer negacyclic convolution of α and A. At a root w of wⁿ=−1 each rotation contributes the same monomial product, including the sign when the index wraps. Consequently [v]ₘ=[α]ₘ[A]ₘ for both characteristics with exactly the same v. Each coefficient is bounded by κT. F3234–F3238 derive vᵢ=qZᵢ modulo P from the two displayed source identities.
- If κT+qB<P, the equality lifts over the integers. When q is prime, q≡5 modulo 8 and κ²<q, both coefficients in any opposite pair have squared sum at most κ². By [F2071](../Akita/OrbitProjection.lean) the nonzero multiplier is a unit in R_q. Hence q divides every Aᵢ. F3239–F3240 apply to an arbitrary short multiplier. F3241 gives the corresponding [dyadic result](I0469-dyadic-lift.md) when part of the quotient is drawn from the enlarged remainder.
- F3243 tightens the adjusted [guard and stride](I0470-guarded-norm.md) numerators to 2⁵⁶. With κ=102 and B=1,108,343,775 this leaves margin 6,336,569,215,490,719,685 even at divisor 2³². F3244 proves the concrete q=65437 result with T=2⁴⁰ under the same bounds at P=2⁶⁴−59. These cover the six [standalone profiles](../observations/O0188-small-norm.md). Recheck whenever the layout changes.

See the [formal statements](../Akita/PackedDivision.lean) and [axiom audit](../../bench/akita-opening-chain/results/packed-division/axioms.log).

## Scope

The theorem starts after obtaining the common weakly opened source for the application. Algebraic decommitment in Definition 10.21 alone does not supply the short product. Neither the folding code nor these lemmas prove transcript extraction or binding. The application must establish exact first-field equations and the true numerator bound for every coefficient of the word, including padding or unrelated sites. The multiplier can vary across words. A scalar q can vary across words too. Do not move a diagonal of unrelated divisors through the convolution. Use [row filters](I0460-row-divisibility.md) or a different representation for that case.
