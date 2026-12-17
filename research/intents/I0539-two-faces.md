---
id: I0539
from: [I0001, I0053, I0266, I0268, I0272, I0402, I0426, I0432, I0436, I0443, I0455, I0456, I0481, I0523, I0532, I0533, I0534, I0535, I0536, F0534, F0666, F0949, F1749, F1811, F3574, F3586, F3590, F3592, F3601, F3602, F3603, F3604, O0242, O0244, O0245, E03746, E03754, E03784, E03785, E03786, E03787, E03788, E03789, E03792]
keywords: [two signed faces, unequal digit scales, mixed term, bivariate coefficient, adaptive lookup, integer inference, activation, signed attention, Gated DeltaNet, Akita]
---

# Can each matrix use only two faces while retaining the mixed correction?

The [total-level product](I0532-level-product.md) improves local precision at a fixed prefix exponent, but the [model opening](I0535-level-model.md) can require three or four physical slots per entry. Keep two signed slots each for Up and Down, or V and O. Let the formal axes be independent of their numerical scales.

## Choose the arithmetic

Write a matrix entry as 2⁻ᵘ(a+b/r) and its partner as 2⁻ᵛ(c+d/t), with r=2ˢ and t=2ʲ. For the same address take table values e,f,g,h, normally the nearest integers to a fixed real function at scales 2ᵏ times 1, 1/r, 1/t, 1/(rt). The verified site contributes

    ac e + bc f + ad g + bd h.

The denominator for the product is 2 raised to u+v+k before including the input units. These four choices can include independent rounding, a zero coarsest label or alternative approximations. At r=t one can also use two linear matrix polynomials and a quadratic table with coefficients h,f,e if f=g. Keep the mixed term bd h as a separate experimental choice. It can hurt if the nearest h is a poor approximation.

Fold the linear products in the appropriate directions before applying this rule. For the [FFN](I0533-level-ffn.md) substitute projected Up and Down entries with the same fixed raw Gate. For [attention](I0534-level-value.md) the four columns use one threshold and centered value differences. Add back each diagonal with its own exact total. The table scales in the latter case should have integer row totals. Coarse diagonals can be negative and require a signed envelope. Preserve the slack checks on the finest mass only.

## Open an ordinary Boolean face

Store a,a+b. Its interpolation at X returns a+bX for every X. Store c,c+d on the other matrix and read at Y. If the next reduction requires one common point across both groups, pay for two groups or a further alignment. Do not multiply two single evaluations in place of a Boolean sum of products.

For fine integer m=ra+b, the endpoints obey m=(r−1)a+(a+b). At 2≤r≤2H+1 they can cover [−rH,r(H−1)] using two copies of [−H,H). A public integer offset on both faces changes m by r times that offset, so sparse exceptions can be projected as constant terms. If a is forced to change by k to fit the faces, b changes by −rk. The resulting site change is

    k(c(e−r f)+d(g−r h)).

Both increments have magnitude at most r/2 under consistent nearest labeling of one unadjusted scalar and even r. A diagonal defined by a sum needs its own bound. Choose the rounding and any carry at registration. A different feasible carry alters the arithmetic, even though the finest matrix is unchanged.

## A common weighted table

At one occurrence write u₀,v₀ for the fine-mass and predecessor directions and l for the predecessor label. Set

    W = (a+bX)(c+dY)+u₀+X²(v₀+Y)
    F = h+Xg+Yf+XYe+X²Y l.

In [Y]WF take the coefficients at X and X⁴. The first gives the four products plus u₀e. The second gives v₀l. For an ordinary activation set u₀,v₀,l to zero. W has unit coefficient at X²Y for every occurrence. Sum over all prescribed positions. Keep all source selections, directions, addresses, tables and claims fixed before the two draws. Each Gated DeltaNet application would still need a valid reduction of its causal dependency.

1. Bind the polynomial in X for the sum of [Y]WF. Check its degree and the selected functional against the claim. The degree cap D is 3 for the activation or 4 for attention.
2. Draw X. Bind a degree-two polynomial in Y with linear coefficient equal to the previous evaluation. Draw Y. Both messages together need D+2 free field elements when one functional is supplied externally.
3. Bind one weighted histogram over the allowed keys. Check its dot product with F at the two coordinates and the two [independent poles](I0272-column-lookup.md) against the original occurrences with weight W. Reject denominators equal to zero.

For N occurrences below the characteristic, M allowed keys and field size q, the ideal risk for a wrong first polynomial or a missing key is bounded by

    (D+2)/q + (N+M−1)²/q².

With valid support, a surviving discrepancy at X forces a false polynomial at Y. With missing support, choose one missing key. Its weight summed across that fiber has X²Y coefficient equal to its nonzero multiplicity. Except at two possible first draws the sum has a nonzero Y coefficient. Outside the roots in the second draw a late table cannot account for that key. No union over missing positions is needed. [F3618–F3625](../Akita/TwoFaces.lean) and [their audit](../../bench/akita-opening-chain/results/two-faces/axioms.log) cover the chart, carry change, projection identity, degree, adaptive link and conditional risk. They assume true endpoint evaluations, fixed source data, field arithmetic and the stated degree checks. They give no extraction, transcript security, integer lift or fixed-request performance guarantee.

Compare bivariate evaluation with [the increment basis](I0536-increment-test.md). The latter can keep extra message coefficients small even with another refinement. Count the actual model openings, orientations, histogram work, carry data and measured drift over full prefixes before selecting a method.

The [local update results](../observations/O0249-two-faces.md) support the mixed correction on the tested grids. Two faces had nearly the earlier pooled FFN error at E=28, but attention remained sensitive to reducing the label exponent for the low digit. Favor role-specific steps, compare the same finest weight grids and account explicitly for both registration offsets and any second opening point.

The [split input comparison](../observations/O0252-direction-grid.md) changes which steps are attractive. In particular (6,4) on attention can beat (4,4) once the input supplies a separate correction. At E=22 test the symmetric (6,6) FFN with its additional term.
