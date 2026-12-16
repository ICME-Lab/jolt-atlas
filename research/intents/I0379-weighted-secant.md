---
id: I0379
from: [I0011, I0048, I0049, I0361, I0376, I0377, I0378, F0007, F0038, F2501, F2586, F2591, F2592, F2593, F2594, E02719, E02724]
keywords: [column weighting, nested extraction, projection fork, short kernel, Gram matrix, product module]
---

# Does the single weighted matrix still force every original diagonal?

In the [projected construction](I0376-nested-gram.md) fix one outer coordinate i. Keep its original column images Eⱼ and diagonal claims qⱼ fixed before the independent weight vector w. At fixed w let S be a set of at least three outer symbols on one line. The intermediate images are Wⱼ+sEⱼ for s in S. The bound intermediate diagonal claims fⱼ(s) need only satisfy

    Σⱼ wⱼ fⱼ(s) = s² Σⱼ wⱼ qⱼ + ℓs + b.

The coefficients ℓ and b may depend on the weights and the outer line. Each column in each row needs an accepted inner triple with that image and diagonal, including a size bound M on responses. Each column also needs two different reference rows with the same first inner difference d. [The pair count](I0377-fork-rectangle.md) permits these choices to depend on the column. Let D and F bound the actions of outer and inner differences, respectively, with all relevant differences invertible.

## Alignment in one column

Use the [inner extraction](I0378-shared-secant.md) first. For references at a,t write their intermediate values as z,u. Set x=(t−a)⁻¹(u−z). Then Hx=E and size(((t−a)d)x)≤4M. For a third row r write its value v with inner difference e. In the size function y ↦ size(de y), all three values have size ≤2FM. Apply the shared-base identity. Unless there is a nonzero original kernel of size ≤6DFM, v=z+(r−a)x. Consequently one affine function of s has B diagonal f(s) throughout S. This proof does not give a bound on size(x).

## Combining columns

The product module with form (v,u) ↦ Σⱼ wⱼ B(vⱼ,uⱼ) is bilinear. Apply [F2501](../Akita/QuadraticForks.lean) to any three common rows. The leading term forces the weighted sum of actual source diagonals. For two weight vectors differing at one column, compare slopes in every column. The two weak multipliers have operator bounds DF, and both cleared values have size at most 4M. [F0038](../Akita/Extraction.lean) gives a nonzero kernel of size at most 8DFM if any slopes disagree. Otherwise the unit difference in the varied weight forces the corresponding original diagonal.

In total, excluding kernels up to max(3FM,8DFM) suffices for the implications here. Only H, E, B and q must agree across the weight forks. The two retained sets, offsets and anchor pairs may differ. An efficient extractor, a security estimate for the altered norm, binding of all message boundaries, and a comparison with alternative application-specific reductions remain separate questions.

See [F2596–F2599](../Akita/WeightedSecant.lean) and [the axiom inspection](../../bench/akita-opening-chain/results/weighted-secant/axioms.log).
