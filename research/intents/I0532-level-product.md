---
id: I0532
from: [I0001, I0266, I0272, I0286, I0306, I0392, I0412, I0426, I0432, I0435, I0436, I0443, I0456, I0481, I0523, I0529, F1802, F1803, F1804, F1805, F1812, F2969, F3022, F3023, F3287, F3523, F3562, O0173, O0184, O0195, O0234, O0235, E03728, E03729, E03730, E03731, E03733, E03736]
keywords: [trilinear product, quantization, coefficient extraction, sparse grid, activation lookup, virtual value, weighted histogram, digit projection, Akita]
---

# How much precision can one coefficient of a three-factor product retain?

In [virtual attention](I0481-virtual-value.md) a small common denominator made three numerical errors large at the same time. In the [virtual FFN](I0443-virtual-swiglu.md) any extra precision of Up, Down or the activation can raise the resolution of all [later residuals](I0523-folded-prefix.md). Reconsider how the product itself is defined. Compare the total-level idea of [sparse grids](https://katana.iwr.uni-heidelberg.de/pdfs/HDA20_notes.pdf#page=138), the triangular slice products in [Ozaki scheme I](https://indico.cern.ch/event/1538409/contributions/6522024/attachments/3097817/5488258/OZAKI_slide_CERN.pdf#page=8) and the earlier [digit axis](I0306-digit-axis.md).

## Keep one total level

Take a radix r=2ˢ and levels 0,…,L. Let A and B be two series of signed model digits with base scales 2ᵘ and 2ᵛ. A finite matrix entry can be chosen by rounding to the finest grid, then taking L centered integer remainders in [−r/2,r/2). In ascending powers of z the first coefficient is the coarse part and the last is the least significant digit. At z=1/r the polynomial thus gives the fine integer scaled back by rᴸ. Use a table eᵢ(x) at the same key for each i, each giving the cumulative approximation at scale 2ᶠ rⁱ. Set E(z)=Σ eᵢ zⁱ. The integer assigned to one site is

    [zᴸ] A(z) B(z) E(z) = Σ_{j+k≤L} Aⱼ Bₖ e_{L−j−k}.

This is the actual inference rule. Only one rᴸ enters its scale. For instance the coarsest pair multiplies the finest table value. At a fine digit on one matrix and a coarse digit on the other, use the coarsest table. Equivalently take all products of three normalized level increments with total level at most L, including level zero as an increment from zero. Telescoping over the table gives the formula above. Compare against the fine-grid product by bounding the omitted increments and all three finest-grid errors. Accuracy on actual inputs remains empirical.

In the FFN, A is the Up projection of a short integer input H and B is a projected Down value. E uses one SiLU address from the raw Gate. In attention the corresponding terms are V applied to H, projected O and mass weights at one shifted score. At base exponents h,u,v,f and Q10 input units the common prefix multiplier is 2^(h+u+v+f+sL−10). Its integer lift, input and score bounds, scale conversions and model registration all require independent checks. The virtual weighted expressions and the ordinary inference implementation must agree at every supplied input.

## Reuse the polynomial column test

Use the [prefix projection](I0529-prefix-terminal.md) and take out any terms on a known diagonal first. Include the suffix coefficient and input directions where appropriate. Denote the fixed occurrence polynomial by A B, or a sum of those products, with degree at most 2L. The nonlinear key is fixed before the column challenge. In [I0272](I0272-column-lookup.md) choose polynomials a,e of degree at most m. Use the coefficients of a in increasing order as weights and the coefficients of e in decreasing order as the functions. Thus d=m+1 and the tested product is

    (1+z a(z)) e(z),     [zᵈ] (1+z a(z)) e(z) = [zᵐ] a(z)e(z).

On a missing key the constant one in the occurrence weight supplies the original guard. The following choices specialize the column test.

| Check | m | a | e |
|---|---:|---|---|
| Gate | 2L | AB | zᴸ E |
| Attention | 2L+1 | AB + u₀ + z^(2L+1) v₀ | z^(L+1) E + f₀ |

The second row returns the desired coefficient plus u₀eᴸ+v₀f₀, where eᴸ denotes the level L label and f₀ the predecessor. These are the two [slack directions](I0436-virtual-mass.md). Subtract the projected diagonal from the value direction at every level and account for every constant separately. At the random point both digit polynomials can be evaluated first and their values multiplied inside the Boolean sum. This commutes with the z evaluation. The same is generally false when evaluating a product of separately interpolated tables at a multilinear position.

Bind the message polynomial of degree ≤2d−1, with coefficient d fixed by the target, before drawing z. Then bind one late histogram with weight 1+za(z) at the original keys. For a fixed input, address, alphabet and projection, fewer occurrences than the characteristic, a field of size Q and the two independent successful pole tests with that same histogram, the ideal error allowance is

    (2d−1)/Q + (occurrences + alphabet size − 1)²/Q².

[F3574–F3580](../Akita/LevelProduct.lean) check the coefficient formula, forward and reverse vectors, both diagonals and the reduction to F1812. [Axiom audit](../../bench/akita-opening-chain/results/level-product/axioms.log). This does not cover deviations in the source bindings, earlier random mixing, the sumchecks proving the tests, PCS security or the noninteractive transcript.

## What may dominate

One original key per site and one late vector still require the author to compute the coefficients beyond level L for the message. At L=2 the gate has d=5 and the attention test d=6. For the honest evaluation compute projected series before a cross product if the axes permit. Account for each early read, control of degree, shifted table returns and the actual work and storage for the extra projections. In particular a normal Akita opening of a recomposed value does not automatically supply the digits at an arbitrary z. One conservative implementation commits separate signed planes as the registered model. Grouping and packing can affect their cost even at the same total number of bits.

The two model families with recurrent state also use the gated FFN. The same algebra could apply to a projected recurrent read with a scalar weight key. It gives no automatic truncation of a state feedback path or of the required response. Test the full fixed workload before attributing time savings.

The [FFN](../observations/O0242-level-ffn.md) and [attention](../observations/O0244-level-value.md) screens both improve local precision at a fixed prefix exponent. For attention the choice of mass bits matters even at the same number of levels. The fine threshold alone permits a negative diagonal in lower coefficients with a [checked integer bound](I0534-level-value.md). Assess the actual model and lookup work before choosing levels.

For two nonuniform digit steps, the [two-face version](I0539-two-faces.md) keeps the fine–fine product as well. A second lookup challenge allows four independent labels, without changing the requirement of one final histogram. Compare its error and attainable digit ranges with another dense refinement.

In [the propagated test](../observations/O0248-level-history.md) the equal-scale allocations differ considerably. Check the registered digit cost of the smallest competitive operator per role. The unrolled product count for forward inference and the terminal of a projected proof are different costs.
