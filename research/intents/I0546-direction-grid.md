---
id: I0546
from: [I0001, I0272, I0432, I0443, I0481, I0488, I0490, I0522, I0523, I0527, I0529, I0532, I0533, I0534, I0535, I0539, I0544, I0545, F3039, F3522, F3574, F3577, F3578, F3581, F3584, F3586, F3587, F3588, O0202, O0242, O0244, O0248, O0249, O0250, E03809, E03820, E03821, E03825, E03828, E03833]
keywords: [input digits, sparse grid, hidden direction, integer inference, SwiGLU, activation labels, value projection, signed mass, Akita]
---

# Can a coarse input raise label precision with the same two model digits?

In the [two-face scheme](I0539-two-faces.md), fine matrix digits force progressively coarser labels at fixed E. At the same time the [normalized direction](I0544-direction-key.md) has enough low bits to spend differently in the expansion. Keep it intact for the Gate, Q, K and score inequalities. Use A and J with H=2ʲA+J on the Up or V side of the product.

## One extra level

First take the same step j on each factor, r=2ʲ. U,V denote two registered digits of the first matrix, D,B those of the second. At a single input coordinate and intermediate index use labels e,f,g at successive exponents with step j. Use the second coefficient in

    (A+zJ)(U+zV)(D+zB)(e+zf+z²g).

Relative to the first coefficient of H(U+zV)(D+zB)(e+zf), the exact change is

    A · [UD(g−rf) + (UB+VD)(f−re) + VBe].

Every added term uses the coarse A. The signed digits of H can be useful even when reducing their precision alone would be too destructive. The first two correction labels are small. The third contribution includes the previously missing product. With two model digits on each side the new challenge still reads one affine combination of the two digits on each matrix. It needs the input A+zJ as well as the original H. Keeping the full projected polynomial for [the lookup](I0272-column-lookup.md) adds one degree in the left weight. At weight degree M and target level L≤M use z^(M−L) times the label polynomial of degree at most L. The coefficient at M is the desired one. All coefficients that affect evaluation at the challenge have to be included. Keep the membership guard for every key.

## Independent steps

On the h=8 grid let u,d be the two base matrix exponents, s,t their respective steps and m=E+2−u−d. For i,k in {0,1} and p=m−si−tk use

    [(A Uᵢ) e_{p+j} + (J Uᵢ) e_p] Dₖ.

Drop any negative label exponent. In the FFN evaluate each rounded SiLU directly on the original raw Gate. In V/O each e_p is a causal weight matrix acting on input positions before O. Find one threshold at exponent m+j. Complete each retained row with its exact signed diagonal. Keep the levels zeroed out entirely when omitted.

This is an ordinary coefficient at degree m+j with powers spaced by j,s,t on the three digit series and labels at their actual exponents. Missing label degrees that can never contribute may be set to zero. A larger degree and additional contractions affect the transcript. A schedule varying j by row requires authenticating that schedule and all induced time weights. The [fixed dictionary](I0545-direction-cover.md) addresses the range part only.

## Integer caps

For ‖H‖≤L on 1024 coordinates, ‖J‖≤16r and r‖A‖≤L+16r. Price the direct products by these two radii and the original column bounds. Alternatively use H on the low label and A on the difference between the two labels. With both labels present, signed nearest at two resolutions gives absolute difference after scaling at most r/2 for SiLU. For attention [F3586](../Akita/LevelValue.lean) gives a variation bound (n−1)r for length n after diagonal correction. If the low label is absent the entire upper label must be priced. Either bound is sufficient when its premises hold. Check intermediate sums too. For the shorter prefixes apply the largest relevant shift of [I0544](I0544-direction-key.md) before testing the field lift.

The main comparison must still be made on complete histories with identical inputs and target tokens at a given quality allowance. Frozen layers can isolate error and arithmetic feasibility before proving or adopting the procedure.

[F3675–F3679](../Akita/DirectionGrid.lean) and the [axiom audit](../../bench/akita-opening-chain/results/direction-grid/axioms.log) establish the coefficient, correction, projection and radius bounds. These apply before testing the candidate on an actual network.

[O0252](../observations/O0252-direction-grid.md) supports a six-bit direction correction on the FFN at E=22 and three bits on V/O at E=26 or E=28 on frozen inputs. The separate threshold control worsened all pooled comparisons. Test prefix widths and quality on propagated histories. The [shortened dictionary](I0550-corner-stride.md) now permits the six-bit correction with three short upper coordinates.
