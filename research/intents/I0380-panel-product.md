---
id: I0380
from: [I0001, I0010, I0011, I0021, I0043, I0048, I0049, I0119, I0170, I0266, I0296, I0298, I0300, I0303, I0312, I0361, I0362, I0376, I0379, F0005, F0007, F0038, F0039, F0041, F0042, F2071, F2599, E02653, E02726, E02727, E02728, E02729]
keywords: [Akita Fold, matrix multiplication, independent ring actions, token axis, Freivalds, bilinear response, signed digits, special soundness]
---

# Can the products already in a layer replace every mixed coefficient?

The [weighted quadratic proof](I0379-weighted-secant.md) still needs extra coefficients. In a dense matrix product every output row is required at every token. Use all those cross equations directly. [Freivalds’ test](https://people.cs.georgetown.edu/jthaler/fingerprinting.pdf#page=3) checks a fixed matrix equality. Here the proposed proof must recover the two operand families from arbitrary accepted [folded responses](https://layerzero-labs.github.io/akita/how/proving/akita-fold.html).

## Different axes

Write A for the challenge ring acting on groups of output rows and C for the challenge ring acting on token groups. These can be separate copies of the same negacyclic ring or have different dimensions. Give the target Z commuting actions of A and C. For a dense product with inner width h the intended placement is

- xᵢ contains h words in A for one weight panel i.
- yⱼ contains h words in C for the input and one word in C for each output row at token panel j.
- Z contains an entire row-by-token tile, with separate actions on its two axes. One possible representation is A ⊗ C over the base field.
- P(x)(y) sums the outer products of the h pairs of words. Gᵢ(y) selects the output tile in rows i.

The local theorem needs only that P is A-linear into the C-linear maps and every Gᵢ is C-linear. Any digit reconstruction must preserve those actions. In particular a shift, clipping operation or rounding division that acts independently on each coefficient cannot be moved through a negacyclic convolution without justification.

## Message order

Bind all images eᵢ=Hxᵢ and fⱼ=Kyⱼ under common inner maps for their respective axes. Draw independent short aᵢ. Bind the left response w before drawing independent short bⱼ. The right response z may depend on both vectors. Require the appropriate size bounds and

    H w = Σᵢ aᵢ eᵢ,      K z = Σⱼ bⱼ fⱼ,
    P(w)(z) = (Σᵢ aᵢ Gᵢ)(z).

For honest responses this tests the sum over all i,j of the original residuals acted upon by aᵢ and bⱼ. The right image need only be C-linear. No multiplication of two challenge symbols occurs inside either response. Each output enters only one source. The left and right images can have separate layouts and bounds.

## Exact extraction

Let u,v be the two nonempty alphabet sizes with unit differences. Suppose a fixed accepting set has density greater than 1/u+1/v−1/(uv). Then the set of outer vectors with conditional acceptance above 1/v has density greater than 1/u. For each such outer vector use [F0041](../Akita/Dense.lean) on the right with additional linear test P(w)−Σᵢ aᵢGᵢ. It gives weak yⱼ satisfying that test and Kyⱼ=fⱼ. With right response bound N, each is short up to its own right gap, with cleared size ≤2N.

If any two right panels at the same index disagree, [F0038](../Akita/Extraction.lean) supplies a nonzero kernel of K of size ≤4LN where L bounds the action of each right gap. Otherwise use the common yⱼ to give the left axis the simultaneous linear test x ↦ (P(x)(yⱼ))ⱼ with targets (Gᵢ(yⱼ))ⱼ. The second use of F0041 gives weak xᵢ with Hxᵢ=eᵢ, cleared size at most twice the left response bound and all equations P(xᵢ)(yⱼ)=Gᵢ(yⱼ).

This implication does not require independent values of w at different left vectors, a rectangle of accepted forks, or per-output error budgets. It is conditional on exact equations and the specified message order. A weak opening may have large coefficients. The argument does not establish fixed-model consistency, digit ranges, compressed-image binding, recursive security, efficient rewinding or Fiat–Shamir security.

## Conditions for a useful reduction

The potential gain comes from using responses that an Akita proof already needs, especially for short signed weights and activations. The comparison is to the [existing shared projections](I0119-weight-basis.md) and [one registered model opening](I0253-early-inputs.md). Separate per-matrix openings could lose that sharing. An output before rounding may have to be represented by an existing quotient and residue instead of an added table. A token-dependent expert or a causal mask leaves missing products and needs its own treatment. A complete price must include all auxiliary table digits, successor lengths, admission tests and tensor checks. A rank-one reading drawn after the two responses have been bound is a candidate for reducing that last cost.

See [F2600–F2604](../Akita/PanelProduct.lean) and [the axiom inspection](../../bench/akita-opening-chain/results/panel-product/axioms.log).
