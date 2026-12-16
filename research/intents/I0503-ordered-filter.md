---
id: I0503
from: [I0001, I0087, I0147, I0161, I0417, I0443, I0460, I0461, I0462, I0468, I0479, I0481, I0491, I0492, I0500, I0501, F3150, F3153, F3157, F3158, F3273, F3275, F3276, F3277, F3333, O0182, O0195, O0203, O0211, E03269, E03270, E03272, E03553, E03554, E03555, E03557]
keywords: [monomial column, deterministic ordering, sparse binary challenge, first bad coefficient, composite denominator, integer projection, Akita, virtual quotient]
---

# Can an ordered projection certify the next integer without a second random family?

A [two-axis divisibility test](I0460-row-divisibility.md) compresses both dimensions of a matrix. A [loose rectangle filter](I0491-short-rectangle.md) can also cover entries without a known numerator, at the price of many signed additions. When a genuine bounded integer numerator is available, trade a longer response for a simpler calculation, especially at the output of an unrounded V/O projection with a large dyadic denominator.

## Conditional experiment

Assume a fixed source R over a prime field of size P. Group positions into rows and integer columns j. For an offending row i suppose

    q Rᵢⱼ = Aⱼ mod P,   q>0,   q≠0 mod P,

with independently bounded integers A fixed before this draw. The other rows may have unrelated denominators. For each row sample a binary support of a polynomial Fᵢ independently and uniformly among M choices. A public sign can be fixed per row or coefficient, independently of the support, before this draw. Use a deterministic monomial Xʲ at column j. Bind a short integer list z of coefficients in [−K,K] for

    Z(X) = Σᵢ Fᵢ(X) Σⱼ Rᵢⱼ Xʲ.

Keep all exponents within the declared range. For two passing choices at i with the rest fixed and replies z and z′, subtract and multiply by q in the field. The difference is the product of the row-word difference d and the integer numerator polynomial. No other row is present.

Let j be the first column where q does not divide Aⱼ, and k the first coefficient where the two words differ. At j+k, dₖ=±1 multiplies Aⱼ. Earlier columns are divisible, and later columns see only zero differences. This integer coefficient cannot be a multiple of q. But the reply difference multiplied by q is divisible. Equality modulo P thus contradicts

    2Kq + Σ_{h active at j+k} |Aₕ| < P.

Here active means the shift j+k−h lies in the support difference. This direct argument includes powers of two, composite moduli, any missing exponents and signs fixed as above. [F3399–F3403](../Akita/OrderedFilter.lean) formalize the first difference, obstruction, support charge, lift and conditional uniqueness. See [axioms](../../bench/akita-opening-chain/results/ordered-filter/axioms.log).

Consequently for a fixed false matrix at most one of the M options on that row can pass coefficient equality. A single fresh polynomial test adds degree divided by field size. Two independent points on the same committed response square that term. The result requires binding the application, evaluating the projected source and accounting for retries, padding and the remainder of the transcript separately. A short reply on a true matrix need not always exist. Permit an independently exact fallback covering the same inputs.

## How to control overlap

With m sites per row sample Fᵢ with exponents 0,m,…,(b−1)m. The supports are uniform subsets of w of these b exponents. Each coefficient of the difference product uses at most one entry of that row. The response has mb slots and M=binomial(b,w). Generating it costs w vector additions per row. At point z the column weights are 1,z,…,z^{m−1} and the row weights use the selected powers of zᵐ. The same mb slots can cover many layers. The row evaluation, storage and openings matter when m is small. More compact spacings can overlap several registered column caps at a single coefficient. The ordinary contiguous choice bounds their number by 2w.

## A causal application

Use the [virtual-value construction](I0481-virtual-value.md) with D=2⁴⁰, |Nⱼ|≤Cⱼ at registration and the old canonical state X=L+65536H. The next state X′ has a bound on its public high part H′. Take Tⱼ=floor((Cⱼ+D/2)/D) and enforce |H′−H|≤ceil(Tⱼ/65536) by F3276. For an authenticated remainder rⱼ in [0,D) bind R=X′−65536H′ and check the field relation

    D R = A = N + D/2 − r + D(X−65536H′).

The numerator cap is Cⱼ+D/2+D(32768+65536 ceil(Tⱼ/65536)). If the filter enforces divisibility, R has an integer representative of magnitude at most floor(cap/D). Check that its square sum lifts. Use the [energy test](I0500-group-energy.md) where the split itself must be canonical. When relying on the next integer induction step the previous state's split and remaining preconditions must also have been established. A bound measured only on the honest row cannot ensure the modular lift.

This is an application filter, distinct from the [weak opening implication](I0468-weak-division.md) for special odd primes. It uses fresh randomness and a new bounded response. Reusing a commitment challenge would require an argument that the same source and directions were already fixed. Compare the added projection and checks with the direct range and with previously certified weak quotients on identical input sequences.

The [isolated 40-bit replay](../observations/O0215-ordered-filter.md) found a 262144-byte shape passing all three example draws. The number of row weights and the concentration of aligned channels still matter. Compare a [general signed bound](I0504-block-filter.md) when only a loose lift is needed. For the large final denominator, a loose state bound alone may fail to recover divisibility.
