---
id: I0345
from: [I0001, I0035, I0144, I0180, I0216, I0220, I0256, I0266, I0267, I0268, I0272, I0285, I0286, I0337, I0341, I0342, F0648, F0652, F0949, F1468, F1755, F1802, F1805, F1967, O0111, O0113, O0128, E02605, E02606, E02607, E02608]
keywords: [variable upper bound, power weights, generating function, one-sided comparison, complement histogram, support, integer division, Akita]
---

# Can the second inequality disappear from every occurrence?

Let xᵢ and mᵢ be integers in [0,L] and [0,K]. A single guarded lookup can establish membership of xᵢ in the first interval. The upper threshold mᵢ can vary with the row or the type of computation. Consider checking xᵢ≤mᵢ for all i. When the thresholds repeat, aim to pay for them once per row and have no second per-cell range witness.

## Count by distance to the threshold

Let N be the number of live occurrences. Bind the sources determining xᵢ and mᵢ, and an early array h indexed by j from zero through K. Its honest entry counts the positions with mᵢ−xᵢ=j. This is a histogram of the complement, not a list of individual complements. A width of ceil(log₂(N+1)) bits per bin suffices for completeness. Store these counts in short signed Akita words with the appropriate offset. For the implication below the verifier only needs a fixed field value per bin.

Use the two polynomials

    P(X) = Σᵢ X^(mᵢ+L−xᵢ)
    R(X) = X^L Σⱼ hⱼ X^j.

For a valid population, P=R with the stated counts. Conversely, a violation of size d=xᵢ−mᵢ>0 contributes to coefficient L−d. Every contribution there is 1 and R has no such coefficient. If N is below the characteristic this coefficient cannot vanish. An arbitrary report, even one of unrestricted field elements, cannot conceal the violation. The order of commitments matters. At a known nonzero point a free coefficient of R would suffice to match any value.

## Two evaluations, one occurrence set

For two fresh independent field elements r, check

    Σᵢ r^mᵢ r^(L−xᵢ) = r^L Σⱼ hⱼ r^j.

All powers are nonnegative, with the constant monomial equal to one at zero. The degree is at most K+L even in a large union of requests. [F2411–F2416](../Akita/GapPolynomial.lean) give completeness and error at most (K+L)²/q² for both true scalar identities on a wrong inequality. The intended reduction uses the [one-histogram test](I0286-affine-lookup.md) on the two diagonal totals. The powers r^mᵢ are weights and r^(L−xᵢ) are public functions of the keys. Keep the fixed report, late projected histogram and their authentications separate. The two evaluation points do not serve as the poles of the subsequent reciprocal check.

## Inference use

For Nᵢⱼ a channel numerator, Zᵢ>0 a row denominator and oᵢⱼ the candidate integer output, use [the earlier parity lemma](I0268-interval-stride.md),

    xᵢⱼ = Nᵢⱼ + floor(Zᵢ/2) − Zᵢ oᵢⱼ
    mᵢ = Zᵢ−1.

The inequalities give the specified nearest quotient, including negative half ties. Values of m are shared by all channels of the row. The two tested powers can be computed from a few early digits per row. Connect m to the true denominator and check the same output used elsewhere. The single ordinary x lookup still requires an integer lift. The input to the new identity can be a decoded label of a more general key, so the method also applies where a range lookup already has a useful function of the residue.

Separate the new costs from the removed occurrence. There is an additional early array, a late field vector, two public functions and private row powers. The full lookup can involve fractions even if both original inequalities used only scalar products. A fixed, narrow range with no varying upper bound needs none of this machinery.
