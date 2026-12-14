---
id: I0110
from: [I0057, I0073, I0079, I0096, I0098, I0104, I0109, F0058, F0158, F0159, F0160, F0331, F0332, F0333, F0334, F0335, F0336]
keywords: [RMSNorm, RoPE, Gaussian integers, centered remainders, quotient elimination, digit packing, sum of squares]
---

# Can we preserve both normalization and positional rotation rounding while omitting the intermediate quotient from the witness?

Replacing Q and K with score differences in [I0109](I0109-scores.md) requires new proofs of integer relations for about 4.56 million components across two requests. Here we consider only the digits for those relations. This extra cost arises only when reducing the amount of Q and K originally made public.

## Known tools and the question

- The fusion of adjacent constraints in [zkGPT §5.2](https://www.usenix.org/system/files/usenixsecurity25-qu-zkgpt.pdf#page=10) considers error relative to an ideal composite function. Simply dropping the intermediate rounding here changed the output. [Sable §§5.6 and 6.6](https://arxiv.org/pdf/2611.14083#page=14) also handles Qwen3 per-head normalization before positional rotation. Its precision, constants and rounding differ from this experiment.
- Congruences can characterize the image of an integer matrix. See [Tao on Smith normal form](https://terrytao.wordpress.com/2022/07/20/using-the-smith-normal-form-to-manipulate-lattice-subgroups-and-closed-torus-subgroups/). Gaussian integers give a concise treatment of two-dimensional rotation. As [Conrad’s Corollary 2.5](https://kconrad.math.uconn.edu/blurbs/ugradnumthy/Zinotes.pdf#page=3) states, an even norm implies divisibility by 1+i. Equivalently, the two components have the same parity.
- We checked when the combined equation and the remainder of the second division can recover the integrality of the omitted first quotient. We also checked a concrete layout of 3-bit digits. We make no novelty claim for this combination.

## Conditions on the remainder

Treat two integers as the real and imaginary parts of a Gaussian integer. R=c+id is the integer used in the registered Q4 positional rotation. R(a,b)=(ca−db,da+cb). The pair x consists of two components of Q or K after 10-bit rounding. Retain the constraint tying x to the original matrix product and the range of x. Each component of m is the product of its gain g and the per-head scale s. Multiply m and x componentwise.

`N = m ⊙ x − e = 2²⁴ y,   H = 16 z + t = R y`

The rounded normalization gives y and the rounded positional rotation gives z. Center the remainders so that −2²³≤e<2²³ and −8≤t<8. Including the lower endpoint in both cases preserves the original handling of negative ties. We subtracted 2²³ and 8 respectively from the nonnegative remainders in [I0109](I0109-scores.md).

Suppose R=FG with F≠0, F dividing 16 and G of odd norm. Then an integer y exists exactly when both conditions hold.

1. `R N = 2²⁴ (16 z + t)`
2. `t ∈ F ℤ[i]`

Necessity follows from the two original equations. Conversely, condition 2 gives H=Fv, so canceling F on both sides of 1 gives GN=2²⁴v. Multiplying by the conjugate of G shows that both components of an odd multiple of N are divisible by 2²⁴. Hence N itself is divisible by 2²⁴ and we can recover the original integer y. [Lean F0337–F0342 and F0350](../Akita/Rotated.lean) also cover lifting field equalities back to integers. Inference still performs both rounding steps without storing the intermediate value in a table.

The identity rotation R=16 illustrates the role of condition 2. For x=(0,0) the correct result is z=(0,0). Yet e=(−2²³,0) gives N=(2²³,0), so even the incorrect z=(1,0) satisfies condition 1 with t=(−8,0). The first quotient would be (1/2,0). Condition 2 requires both components of t to be multiples of 16, ruling this out. See [F0343](../Akita/Rotated.lean).

## Five cases determined by the model

Let p=gcd(c,d,16). If exactly one of c and d is odd after dividing both by p, take F=p. If both are odd, take F=p(1+i) and also check that p divides 8. We verified this decomposition for every angle in the actual data. [F0341](../Akita/Rotated.lean) explains why the parity bit can be shared. We make no such assumption for arbitrary coefficients, including R=0.

|F|Count among 32 positions × 64 pairs|Condition on t|Total 3-bit digits for both components|
|---|---:|---|---:|
|1|470|4 bits per component|4|
|1+i|147|Share parity and keep the top 3 bits of each component|3|
|2|205|Both components even|2|
|4|31|Both components divisible by 4|2|
|16|1,195|Both components zero|0|

The [experiment](../../bench/akita-opening-chain/research/qwen-fold/rotation.py) checked all 256 possible t values for each of 114 distinct R values. The remainders obtained by directly rotating integer pairs and those allowed by these conditions formed identical sets, covering 19,428 of 29,184 cases. Separately, we can store the ordinary remainder e divided by gcd(m,2²⁴). See [F0347](../Akita/Rotated.lean). For zero gain g we have e=0 and use no inverse.

## Lifting field equalities to integer equalities

Let U be the sum of squares for each group of 128 components of x. Assume 0≤U≤2⁵³ and the checks in [F0332](../Akita/ScoreBridge.lean). Use r=⌊√(32U+4295)⌋ and s=⌊(2³¹+r)/(2r)⌋. Each component satisfies 5|x|≤r. This gives |x|s≤322,122,547 and, for |g|≤98,816, gives |N|<2⁴⁵. With |c|,|d|≤16, |z|≤2²³ and the remainder bounds, each side of the combined equation has absolute value at most 2⁵². We can lift from modulus 2⁶⁴−59 to the integers. The recovered |y|<2²¹ also fits the original signed 24-bit check. See [F0344–F0346 and F0350](../Akita/Rotated.lean).

## Keeping addresses fixed across inputs

We compared widths that depend on U with a predetermined layout. The [measurements](../../bench/akita-opening-chain/results/qwen3-fold/rotation.csv) use registration constants and the published integers for two requests. We checked actual digit packing and decoding, sums of squares, remainder bounds, the combined rotation equation and agreement with the original Attention output.

|Additional 3-bit digits|Japanese T=26|English T=27|
|---|---:|---:|
|x, y, z and both remainders|76,038,144|78,962,688|
|Remove y|58,146,816|60,383,232|
|Also use the conditions on t|55,138,944|57,268,512|
|Also remove known low bits of e|52,038,585|54,052,302|
|Also derive widths of x and z from U|41,595,695|43,208,377|
|Allocation for occupied rows in the fixed layout|48,410,544|50,272,488|
|Entire tables in the fixed layout|50,331,648|50,331,648|

With variable widths and the byte streams padded to multiples of 8 digits, the total across both requests drops from 58,125,312 bytes to 31,801,530 bytes, a 45.29% reduction. With tables sized at 2²⁴ cells each, the fixed layout fits in the same three tables. Variable widths require recomputing addresses for every component. We therefore chose the fixed layout for the Akita experiment.

- For x we assume a signed 24-bit input before projection and verification of the original normalization over 1,024 components. In the first 3 layers the gain vector for this normalization has norm at most 7,000, so the sum of absolute values of the 1,024 normalized components is at most 448,512. With signed 12-bit registered weights, the rounded projection has absolute value at most 897,024. Use 21 bits for these layers and 24 bits for the remaining 25 layers. See [F0353–F0354](../Akita/Rotated.lean).
- For z we use |x|s≤218,942,668 from (2s−1)r≤2³¹ and 5|x|≤r to derive signed bounds for each gain and the rotations at the first 27 positions. Use the maximum required width across positions. For e remove the low bits known from the gain alone. For t reserve the maximum number of slots for each pair of components. Pad the 126 digits across 64 pairs to 128 digits and fix unused slots to signed zero. See [F0348–F0352](../Akita/Rotated.lean).
- At each position x takes 678,912 digits, z takes 502,696, e takes 594,320 and t takes 86,016. The total is 1,861,944 digits × 27 rows, or 50,272,488 digits. This leaves 59,160 spare digits at the end of the three tables. A 28th row would not fit. See [F0355](../Akita/Rotated.lean). This cutoff depends on the layout tested.

## What we verified with Akita

The [standalone test](../../bench/akita-opening-chain/research/qwen-fold/rotation.rs) passed the three fixed-layout tables to Akita. Each contains 2²⁴ signed 3-bit digits. Moving from five tables in the simple layout to three reduces the space for additional digit tables from 30 MiB to 18 MiB per request. This excludes tables after random weighting and the prover’s overall peak memory.

- Fix the test identifier, request name, catalog and three commitments before sampling a common point in 24 variables. Open the three evaluations together, computing them directly from the original digits in groups of 4,096 components. This avoids building a full-length extension-field table for evaluation. The test establishes no reduction in Akita’s internal workspace.
- We discarded the original digit tables and private prover handles, then reread the serialized commitments before verification. Commitments totaled 768 bytes. Openings took 74,525 bytes for Japanese and 74,356 bytes for English. The 48 bytes for three evaluations and the common setup count separately. Both requests rejected changes to each evaluation, a change of point, swapping the first two commitments and truncation by one trailing byte. See the [reproduction instructions](../../bench/akita-opening-chain/research/qwen-fold/README.md) and [check log](../../bench/akita-opening-chain/results/qwen3-fold/checks.log).
- The current inference proof still publishes Q and K. These three tables are additional witnesses for a proposal to reduce public values. The current inference proof size stays unchanged. This opening alone cannot check the allowed range of each digit, the input projection, the sum of squares, the combined equation or agreement with score differences. In particular, narrow top digits, shared parity digits and unused cells need separate restrictions.
- The next costs to compare are coefficient reads when adding these restrictions to the [existing digit checks](I0101-range-cost.md), the computation to reduce [score differences](I0109-scores.md) to the same point and the incremental cost of the final opening. Overall soundness after making the protocol noninteractive, hiding and GPU runtime remain unverified.
