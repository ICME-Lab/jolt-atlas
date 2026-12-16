---
id: I0412
from: [I0132, I0160, I0406, I0409, I0410, I0411, F2730, O0135, E00387, E00399, E02840, E02844, E02846, E02848, E02849]
keywords: [integer rank one, quantization, RoPE, RMSNorm, scaling, Frobenius norm, regularization, signed budget]
---

# When can we quantize a product by searching a single scalar?

If an integer computation only needs two factors through their products, independent rounding can waste precision. For example [E00399](../events.md#L416) combined Q/K normalization and rotation at one rounding site. At a fixed frequency, the original gains across layers and roles and the public trigonometric coefficients across positions form a rank-one target. Keep the reciprocal and the denominator explicit. The factorization avoids storing a separate phase table per layer.

[Gribonval, Mary and Riccietti](https://www-pequan.lip6.fr/~tmary/doc/rank1quant.pdf) exploit scale freedom in floating-point quantization. [SmoothAttention](https://arxiv.org/html/2405.04532v1#S4.SS2) balances paired Q/K channels. Here take any independent feasible sets P and Q for the two vectors. They can couple all coordinates within one vector, for example with the [signed mass cap](I0409-mass-prices.md). Choose nonnegative penalties r,s and real x,y. Fold any fixed denominator into the target. Minimize

    L(a,b) = ‖xyᵀ − abᵀ‖²_F + r‖a‖² + s‖b‖².

Large factors can amplify subsequent rounding errors. Penalties are one possible preference when choosing factors. No distributional assumption about inference errors is needed to minimize this objective.

For each scalar t let A(t) be any nearest feasible vector to tx, with B defined similarly for y. For any candidate pair, fix b and replace a by

    A(⟨b,y⟩ / (‖b‖² + r)).

Then replace b by B at the analogous scale for the new a and s. Both replacements can only decrease the loss. A zero denominator makes the corresponding choice irrelevant, and the theorem uses zero as the scale. Enumerating A's image and following each of its elements by its best B therefore covers a global minimizer whenever one exists. A single alternating trajectory need not find it. The two constraints must factor. A shared budget between the two vectors would require considering the split as well.

## Two finite searches

- With a signed integer box, sign-align the factors and consider a nonnegative scale. The first vector changes only when some magnitude k rounds to k+1 at t = (2k+1)/(2|xᵢ|). Sort these values and batch ties, using a consistent nearest endpoint at the tie. At zero penalty the second vector's optimal scale is nonincreasing. The energy divided by alignment of the first vector is a weighted mean of the successive increments' ratios. Each next ratio is at least that mean.
- Under a coupled finite mass budget, the univariate cost after dropping t²‖x‖² is a family of lines with intercept ‖a‖² and slope −2⟨a,x⟩. A strict switch on the positive ray increases the winning energy. A nearest-vector oracle can expose intervening winners by querying the intersections of two competing lines. Equal-cost lines need only a canonical choice. State an enumeration bound before applying the search to large budgets.

[F2739–F2743](../Akita/ProductGrid.lean) and [axioms](../../bench/akita-opening-chain/results/product-grid/axioms.log) check the general reduction, zero case and strict switches. For a quantized rotation the target can be an exact rational representation of a specified table. Account separately for approximating the ideal trigonometric values, real input distribution, the last rounding, physical coefficient precision and all remaining proof costs.
