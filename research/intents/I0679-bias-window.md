---
id: I0679
from: [I0001, I0303, I0306, I0310, I0311, I0408, I0409, I0410, I0658, I0674, I0678, F2127, F2130, F2131, F2155, F2156, F2727, F2732, F2733, F2734, F4664, O0358, E04782, E04783]
keywords: [Akita, digit convolution, registered affine action, radix 24, signed 16-bit input, zero bias, field recomposition, weight budget]
---

# Can an offline bias enlarge the signed coefficient budget and disappear at recomposition?

A [registered action](I0310-common-columns.md) multiplies fixed signed weight digits by a public digit vector. Consider [three radix-24 weight places and fourteen public places](I0408-radix-atoms.md). Their ordinary product has sixteen places and fits a 16-position axis without wrap. Each public digit lies in [−12,11]. For one output coefficient of the convolution, treat absent terms as multiplied by zero. On the full digit box its value z is in a known integer interval. We want the actual source passed to Akita to be one signed 16-bit word at this position.

The symmetric test 12L≤32767 on total absolute weight digit mass L allows 2730. [F2732](../Akita/MassAxes.lean) accounts for the asymmetric alphabet by retaining signed imbalance. Try instead adding a fixed b to the coefficient before the inner map. Determine exactly when this works with the whole interval [−32768,32767]. Require the ordinary physical representation to admit this interval and spell out the symmetric variant.

For the entire row ask for b₀,…,b₁₅ such that each addition fits and Σ24ʰ bₕ vanishes in the base field used for recomposition. Then decoding the product in that field requires no extra query. This is separate from any modulus of the inner map. Charge the aligned static image of the correction. Authentication, placement, any first-digit convention and the rest of the [ordinary construction](I0303-derived-commitment.md) are still required. The technique applies only if consumers need the recomposed value or can account for the shift separately.

## Admission and registration

[F4668–F4672](../Akita/BiasWindow.lean) use the independent box −c≤uᵢ<c. Put S=Σwᵢ, D=(2c−1)Σ|wᵢ|. The extrema of the product are (−S−D)/2 and (−S+D)/2. They are realized by choosing endpoints according to the signs. Therefore the admissible biases b for a source interval [L,U] are exactly

    2L+S+D ≤ 2b ≤ 2U+S−D.

Their count, if nonempty, is U−L+1−D. At radix 24 and mass 2849 the span D is 65527. For [−32768,32767] there are nine consecutive choices. At 2850 even the full signed interval fails. With the symmetric [−32767,32767] there are eight choices at 2849. A simple common choice for the full interval is 8 floor((S+7)/16). For the convolution one may use all weight digits and assign zero to the missing multipliers on a given degree. Thus the same centered range covers every degree even when some edges have more room. This argument bounds responses and does not assume a wrapping hardware accumulator.

For a fixed correction table B, a linear inner map A and an arbitrary outer transformation F, form

    F(Σⱼ Uⱼ A(Vⱼ) + A(B)) = F(A(Σⱼ Uⱼ Vⱼ + B)).

The fixed extra image is registered per aligned block. In a layout of m feature images of the same shape the raw multiplier on this part of registration is (m+1)/m. This is not an estimate of total storage or proving time. It assumes all model-dependent quantities are fixed and authenticated and the same correction is used for every selector. The [ordinary derived-action requirements](I0303-derived-commitment.md) remain in force. No linearity of F is assumed.

## Eliminating the correction at the terminal

[F4673–F4677](../Akita/BiasRecomposition.lean) work at any even radix B=2c. With n places and a positive output modulus p≤Bⁿ, suppose each place i has at least B consecutive allowed biases, starting at aᵢ. Subtract the weighted sum of the starts from the desired residue and take a representative in [0,p). Add its n ordinary base-B digits to the starts. Equivalently use the translated centered digits of F2733. The biases now recompose to the desired residue. Choose zero to leave the output unchanged. A full run of sufficiently many consecutive low places also suffices if other places are chosen first and included in the target.

For B=24, n=16 and p=2⁶⁴−59, at every degree with mass at most 2848 the span is at most 65504. There are at least 32 signed-word choices, or 31 in the symmetric interval, so F4677 applies. This is 118 more signed units than the simple 2730 budget, a 4.32% increase. For a single unsplit row this can remove a full copy at a capacity boundary. For a row already accepted without correction the extra fixed image need not be worthwhile.

## A sharp limit of the box model

[F4678–F4682](../Akita/BiasLimit.lean) give a matching obstruction at 2849. In the two highest weight digits of two features put 1430 and −1419, with all lower places zero. Each nonzero output degree from 2 to 15 then has range [−32769,32758], forcing every high bias into [1,9]. The two low positions admit any signed word. The [finite check](../observations/O0362-bias-span.md) explains why even this slack cannot make the correction vanish. The example can also be split among many smaller coefficients with the same positive and negative sums when the independent box and layout admit them.

This is sharp for a uniform guarantee depending only on absolute mass, under independent public digits, the sixteen fixed place weights and a static correction that evaluates to zero. The actual centered representation of a field element has a stricter top digit. Public equality polynomials also have dependencies. Neither the obstruction nor the numerical gain is a bound on the best possible Akita scheme.
