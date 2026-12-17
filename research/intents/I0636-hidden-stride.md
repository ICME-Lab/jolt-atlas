---
id: I0636
from: [I0001, I0170, I0601, I0611, I0619, I0620, O0029, O0036, O0326, O0340, F4227, F4228, F4229, F4230, F4231, F4232, F4235, F4237, F4238, F4239, F4240, E04540, E04542]
keywords: [hidden stride, direction code, first passing point, conservative bound, reciprocal, secant, tangent, stage contraction, RMSNorm]
---

# Can a public band certify a hidden stride without dividing by it?

[Earlier normalization certificates](../observations/O0036-reciprocals.md) avoided sending scale values. After [the slack change](I0620-direction-slack.md) we still send the ladder point. Each stride costs two bytes in 57 records per source position, on top of the remaining one-byte label, jump and wide corrections. Test the following option with exactly the current inference and allowed exceptions.

## A simple regular case

Let B=65536, E=4295·2⁴⁶, q=2ᵏ−1. Take 1≤k≤16. For the registered stride c strictly past the first point in the band the predecessor of d=B+qc is a=d−q. Require an empty jump list. Send k and the parity of c. With first and last eligible strides L and U of this parity, encode c=L+2i. Place i and (U−L)/2−i at the two spare words 10 and 11 of the first margin strip for stage s. Prove the exact sum and word memberships. The stride, d, a and floor(d/2) are affine in i. The upper digit range and the energy slack radix are public.

For all eligible c take integer affine functions P and G with P≥ceil(E/d) and 0≤G≤floor((E−1)/a). Use the tighter slacks

    V = d(R²−N)−2C−P
    W = (2d−a)N+2C−aR²+G.

Use the old bound Q=cap²−N and the same limbs. A row is eligible only if both slacks are nonnegative. Reveal c and retain the old exact proof on any other row, including a short crossing, a jump or an outlying band. An honest fallback has to remain available even on a regular row. Prove the field lifts and the implication of the two original scores without asserting that P and G equal the quotients.

Price the two constants from monotonicity first. For a tighter bound use a line of integral slope −r through or above both endpoints of E/d. For the predecessor bound use G(c)=g−rc and choose g from

    qg + r(B−q) ≤ 2√(qr(E−1)).

Check the sign and range over the band. The square root is a public integer calculation per band. There is no square root per admitted row in the reader. Compare exception counts at the old control histories and keep the two approaches distinct.

## One scalar per stage and time

As in [SlackFold](../Akita/SlackFold.lean), replace N by cap²−Q. The constant term in the projected equality is now affine in i. Move the unknown part into the unused fifth product of the margin strip. Account for the first right endpoint containing the actual hidden d. Check the stride complement with a fresh independent coefficient. The linear transcript eventually asks for c times H or U in state reconstructions and the right terminal of the energy row. Contract the public channel coefficients of each row first. Consider a single degree-two product reduction over 64 stages and n padded times after all these coefficients are fixed. Its endpoints are a linear read of i and a linear read of the original trace. No unreduced value may be accepted just because its marker or row is regular. Charge new fields, draws, GPU work and reader time before deciding.
