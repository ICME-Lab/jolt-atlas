---
id: I0292
from: [I0001, I0167, I0172, I0185, I0220, I0254, I0256, I0265, I0266, I0286, I0287, I0290, I0291, F0534, F0666, F0949, F1129, F1500, F1503, F1811, F1964, F1965, F1966, F1967, F2012, F2030, E02370, E02380, E02381, E02382, E02383]
keywords: [positive multiplicity, sparse deficits, upper digit, early histogram, affine projection, missing key, disjoint support, byte packing, Akita]
---

# Can one guard remove a range test for each correction address?

In a [two-key lookup](I0291-tiled-plateau.md) most symbols can occur only with the same public weight. A general extension-field entry there wastes signed digits. First separate the alphabets. Then consider the direction in which a correction changes the multiplicity.

## Split one histogram

For N pairs take disjoint integer representatives A for the residuals and B for the small codes. For instance use b=−2−q in [−M−1,−1] with M=J+S and all residuals nonnegative. Keep the residual mark a=L and the second mark b=−1. Justify injectivity of the combined alphabet in the field.

Use the [matrix projection](I0286-affine-lookup.md) with a public weight r on a, and a weight w+x·t+y·v+r+s on b. In the tiled example t contains the extremal test and v the projected fine residual. The two independent shifts r,s give one guard on the union and one on b alone. Set every b function to zero on A.

At both poles and in every function column use the combined table

    C(k) = r·u(k) on A,    C(k) = c(k) on B.

In the simplest case u is the actual multiplicity. Commit it early with the short source. A field value reconstructed from the digits suffices. There is no additional range proof for each u. Only the small c depends on the column draw. Bind it before the poles, possibly disclosing its entries. This variant would add 4096 bytes for 256 two-coordinate field entries. A late Akita group is another choice. Distinguish any disclosure or extra opening from offline data.

## Choose the sign of a list

For a uniform radix F and public upper cap U(k), choose a digit u(k) in (U(k)−F,U(k)] and include the location k as a correction of weight F exactly d(k) times, where

    d(k) = ⌊(U(k)−m(k))/F⌋,    u(k) = m(k)+F d(k).

Use a signed offset for the digit. The representation exists exactly for m(k)≤U(k) and has this forced number of repetitions for this interval. Increasing the cap to cover a large outlier can be expensive. Caps may depend on public subintervals. Alternatively group repeated addresses with known positive weights F·2^j using the binary digits of d. Include the mass of every submitted group. Any adjustable layout and all addresses must be fixed before projecting the columns.

Write extra occurrences r h_i/(z−x_i) on the same side as the actual residuals. A large number of copies can use one address with a public weight h_i>0. The key x_i can be any authenticated field element. No independent range, order or distinctness check is necessary. The contribution of an illegal address to the guard has the same sign as a real hit there. By contrast, putting an unrestricted positive excess on the table side would allow a single location of weight F to cancel F illegal hits at every pole.

## Why the roles remain separate

Assume 2N+Σ h_i < p, with p the characteristic. A missing key has strictly positive integer mass below p. Its affine discrepancy therefore has a nonzero coefficient on r. If all keys are in the union, any false matrix row again yields a nonzero affine discrepancy. For D the union and n the actual number of submitted occurrences including locations, the two-pole argument has conditional loss at most

    1/Q + (n+|D|−1)²/Q²

over a field of size Q. This counts a weighted address once in the degree. At mass p a single bad hit with a correction of weight p−1 would escape every pole. The characteristic test is material.

Check the indicator of B with both mass targets N. Every real b must hit B because the b-only target counts N. That exhausts the positive guard there, so no a or listed location can be in B. Check the indicator of the residual mark with total mass H and b-only mass zero. The H attained marks exhaust this mass once [the tile and extremal tests](I0291-tiled-plateau.md) have succeeded. No deficit is needed at the residual mark. With all other functions supported in B, the correction addresses only affect the rational equations and the indicated guards. Use the full projected cross totals before the random draw.

Neither arbitrary supplied digits nor a false cap can create an invalid inference accepted by these exact tests. A cap or list length that is too small may exclude an honest execution. Provide a complete wider branch or justify the bound.

## When dense counts fit for free in the shape

For 448 heads of 1024 tokens pack one 2²⁸-byte source polynomial. The mirror body has 448·2¹⁹ positions. Place the four 2²⁰ residual windows at four bytes per count in the next 2²⁴ positions. One high word per 128 pairs needs two bytes, hence two 2²¹ blocks. Give the 448·512 tail entries a final 2¹⁸ block. The aligned end is 256114688. This fits with no compressed counts even at the worst possible multiplicity of one ordinary key. The mark count is fixed separately. The extra table reads, contiguous subcube projections, reciprocal work and range occurrences are still present. Tight packing or a short input can favor another choice.

[F2033–F2044](../Akita/DeficitLookup.lean) and [axiom checks](../../bench/akita-opening-chain/results/deficit-lookup/axioms.log) cover the weighted guard, conditional projection risk, algebraic representation, role exclusions, failure cases and shape. They assume exact continued reductions and binding. They make no claim about the best physical catalog, privacy, or Fiat–Shamir composition.
