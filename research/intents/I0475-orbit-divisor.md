---
id: I0475
from: [I0112, I0114, I0296, I0414, I0419, I0425, I0460, I0468, I0472, I0473, I0474, F0381, F0382, F0383, F0385, F0386, F0389, F2071, F3199, F3235, F3237, F3240, F3245, O0186, O0188, O0189, E01118, E03369, E03370, E03371, E03372, E03373]
keywords: [Akita, challenge subring, coefficient packing, variable denominator, row divisibility, monomial embedding, negacyclic convolution, carrier, residue classes]
---

# Can the divisor change inside a packed word?

The [ambient argument](I0472-packed-division.md) uses one scalar per ring word. [Row divisibility](I0460-row-divisibility.md) used additional projections for varying scales. A property previously used to [speed up the response](I0114-packed-response.md) also makes it possible to prove divisibility with a different scalar for each logical row, including when several rows share one word.

## Restriction to one residue

Take the direct coefficient layout in [Akita (37)–(39), Lemma 4.2 and Definition 10.22](https://opencryptology.org/2026/1983/text). Write n for the carrier degree, H=k·h_car for the full embedding step and P for the base characteristic. The ambient dimension is nH. The embedding of the weak multiplier is α(Xᴴ) for α in the smaller ring with variable U and relation Uⁿ=−1. It preserves coefficient norms. A weak certificate supplies a unit, hence a nonzero multiplier. Take its centered integer coefficients and use the [same digit recomposition](I0472-packed-division.md) across one aligned word.

For any source v and short product z, group coefficients by the remainder k on division of the index by H. Here k is a local residue from 0 to H−1. If vₖ has coefficients v[k+Hi], then

    v(X) = Σₖ Xᵏ vₖ(Xᴴ),
    α(Xᴴ)v(X) = Σₖ Xᵏ (α vₖ)(Xᴴ).

F3254–F3256 give the expansion and multiplication. Equality to z in the ambient ring implies αvₖ=zₖ in every smaller ring by coefficient uniqueness, F3257. Integer representatives of v need no shortness assumption. Each corresponding zₖ inherits the product bound.

For any fixed k suppose qₖvₖ=Aₖ pointwise modulo P. Require n a power of two at least four, a prime qₖ≡5 modulo 8 with a square root of −1, and

    ‖α‖₁≤K,     ‖Aₖ‖∞≤T,     ‖zₖ‖∞≤B,
    K² < qₖ,    KT + qₖB < P.

F3258 gives qₖ dividing every Aₖ coefficient over the integers. Reapply it separately at each k. No common multiple of the divisors enters the room bound. Other residue classes need no scale equation for this particular implication. Every position of the class in use, including its padding, still needs one. Use the [witness step](I0473-weak-checkpoint.md) after obtaining the specified root certificate.

## Physical requirements and applications

In the [reordered source](../Akita/PackedResponse.lean) the i index strides by the position count times H. Place the n channels on that axis and place the desired row labels on stationary axes. For n=64 a 128-wide query can occupy two whole classes. For n=128 it occupies one. For n=256 two different row divisors cannot automatically coexist in the same class. Replan the source, pad or use a shared divisor. The [catalogs](../observations/O0188-small-norm.md) include all three values. A 256-wide hybrid head admits all three. Check every selected physical layout, its opening points after permutation and the source encoding. This result assumes the monomial embedding and direct coefficient relation. It does not analyze evaluation trace packing.

Choose the divisor together with a [raw Q/K scale](I0474-raw-head.md) or the [attention mass](I0414-mass-grid.md). For instance q=65536+65535c admits two full 16-bit digits at stride c for 1≤c≤65536. A row label can fix a good prime and a multiplier and certify the corresponding energy interval. Test both the numerical density of these choices and the price of binding the label. A varied q does not justify changing the underlying signed alphabet, commitment profile or verifier work for free.

See [Lean](../Akita/OrbitDivisor.lean) and [axioms](../../bench/akita-opening-chain/results/orbit-divisor/axioms.log). The argument takes the embedded multiplier equation and field checks as hypotheses.
