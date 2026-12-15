---
id: I0314
from: [I0001, I0051, I0114, I0273, I0296, I0297, I0299, I0300, I0312, F2071, F2075, F2192, F2193, E02500, E02501, E02502, E02503, E02504]
keywords: [anti-concentration, signed monomial, random walk, finite field, additive character, error correcting code, Fold, projection, Littlewood-Offord]
---

# Can distance replace many independent shifts on each model block?

[An independent short selector](I0296-orbit-projection.md) can touch 31 signed shifts at every position. [Sampling code coordinates](I0273-coded-rows.md) needs enough queried coordinates and all the associated bindings. Consider a third way to spend redundancy. First apply a short linear code E across folded positions, then use one signed shift per encoded coordinate. A known model permits precomputation of EW. A cheap enough transform can also be computed after registration without storing EW.

## Fix the original claim first

Use the [shared reading schedule](I0312-shared-fibers.md). Bind the original partials Y before drawing independent labels at the encoded positions. Check all lanes of the equations for

    Σⱼ cⱼ (EY)ⱼ,    G = Σⱼ cⱼ (EW)ⱼ.

For a false reading fix a component in a finite field on which the error is nonzero and assume this component respects the action of E and each selector. If E has distance d over that field, at least d terms survive. A single zero in the entire ring forces a zero in this component. Equality in the component alone would be insufficient for all possible errors. There is no union bound over possible components when one is selected from the fixed error before any label is known.

## A balancing bound for finite fields

Compare [the balancing lemma of Juškevičius and Kurauskas](https://arxiv.org/pdf/1912.08770#page=2) for discrete real vectors. Here the relevant sum lives in a finite field. No assumption of equal, small or random error coefficients is available.

Write K for the field, J for a finite label set and v for its step values. Negation must permute labels. Take a primitive complex additive character χ and put

    W(t) = Σⱼ χ(t vⱼ).

Suppose a fixed coefficient vector a indexed by n positions has at least d nonzeros, with d positive and even. Let Z(a) count the length-n label tapes giving Σᵢ aᵢ v(labelᵢ)=0. Orthogonality gives

    |K| Z(a) = Σₜ ∏ᵢ W(t aᵢ).

Select d surviving positions. Each other factor has magnitude at most |J|. For each t apply the arithmetic–geometric mean bound to the d-th powers of the d selected magnitudes. In the sum over t each nonzero multiplier aᵢ permutes the arguments. Thus

    |K| Z(a) ≤ |J|^(n−d) Σₜ |W(t)|^d.

Symmetry makes W real. Because d is even, the last sum equals |K| times the length-d return count Z(1,…,1). The resulting probability bound is sharp for a vector with d equal nonzero coefficients and all other coefficients zero. A particular code may exclude that vector.

## Where the low-bit structure enters

For a signed shift alphabet, v is the image of ±Uʲ with U^S=−1. It costs a signed permutation on the original short integer words. If no nonzero walk of d steps in this alphabet can vanish upon passage to the field without vanishing as an integer vector, the reference count is an ordinary lattice-walk count. Investigate the [unit theorem](I0296-orbit-projection.md) and the exact count separately. A large code over arbitrary field coefficients would lose this implementation property. A short encoder can still enlarge the squared energy of each output, increase the required number of digits and cost an extra pass.

[Theorems F2222–F2230](../Akita/BalancedWalk.lean) and [axiom checks](../../bench/akita-opening-chain/results/balanced-walk/axioms.log) give the distributional inequality and its application to a subset of accepting tapes. They do not assume a particular field component, code or transform. Price the initial contraction, extra registered data, encoding work, all projected source digits, image disclosure and verifier costs. This application argument does not change the sampler of the underlying Akita commitment.
