---
id: I0557
from: [I0001, I0111, I0114, I0392, I0432, I0472, I0473, I0475, I0512, I0527, I0551, I0554, I0555, F1749, F3239, F3242, F3257, F3712, F3714, F3717, F3721, F3735, F3742, F3747, O0132, O0254, O0256, E03894, E03896, E03909, E03913, E03915, E03916, E03917, E03918]
keywords: [Akita, stationary bit, common point, recomposition, Gated DeltaNet, prime clock, independent upper digits, weak product, gain, precision]
---

# Can a fixed digit ratio eliminate an entire terminal and shrink both recurrent codes?

In the [prime clock](I0554-prime-clock.md), only v+c w is read outside the weak certificate. No separate equality of v or w with a canonical digit is required in the proof. This is more freedom than in the [three-plane projection](I0551-triple-layout.md).

## Put both digits in a single column

Add a stationary bit to each code column. At every logical index store low at bit 0, high at bit 1, putting both inside the same block and outside the carrier as in [I0475](I0475-orbit-divisor.md). Keep all logical coordinates, especially the 128 channels of one time and head, in the same order on both sides. The affine evaluation at c/(1+c), scaled by 1+c, is exactly the desired code. It needs no auxiliary scalar. It also works after every common linear projection over the other variables. An alternative transposes one stationary time bit with the digit bit. Use that time bit as a polynomial index. It can still be interpolated at the original challenge t.

This consumes one specific evaluation axis. Other data using that axis at t may need a distinct point or the degree-two reduction of F3714. Two codes at different radices can have the same issue. Use the [grouped layout](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/advanced-relation-layouts.md#L47-L63) for a separate upper group. Check alignment on actual packed roots and the full set of needed evaluations. A physical carrier running through two times with different primes cannot be justified by these formulas.

## The 512 by 128 case

Take a=1, D=p=65536+511C, 26213917≤p≤33420000, q=8380861. Keep ρ²D=2²³ and 512h²≤D. The [narrow interval](I0554-prime-clock.md) becomes nine and seven upper bits, using C and T=(q−65536)/127. Their joint product has 65536 entries. Use two signed nine-bit inputs (the second only needs seven) and price the crossed discrepancy. All nearest remainders, both virtual lows and the table comparison still have to be proved.

At 257·65536≤M≤511·65536, the half-unit error on the interpreted innovation survives the wider D, since 14800000≤ρD≤2²⁴. With |V|≤4096 and gain g=8 or 16, write X=64(4096g+1/2). By [the live bound](I0555-live-moment.md) at up to 4096 steps use |ρm|≤(X+4096g)M, |l|≤XM. Thus |m|,|l|≤286000000000000 since ρ≥1/2. Both honest codes fit two centered radix-4096 digits, the high one signed 12 bits at gain eight and 13 at gain sixteen. The same narrow low digit works at both gains. A single common point now suffices for the raised group.

If the same multiplier has mass ≤102 and recomposed output bound 134479359 on each source, the worst-case lift is

    102(286000000000000+33420000) + 33420000·4097·134479359
    = 18442319831773500000 < 2⁶⁴−59.

Apply the single prime argument at each prescribed divisor in causal order. Only a weak output cap is used in the lift. Honest digit bounds alone are insufficient. The 13-bit case revises six high primes from the [older table](../observations/O0256-prime-clock.md) to buy this particular lift. A smaller measured cap can keep the older primes. A pair with different radices is a separate control.

This analysis leaves the full inference protocol, the prior bounded execution, the field proof, security of the surviving short certificate, all metadata and the price of the rest of the proof open. In particular the proposed proof of the existing read is a control for possibly omitting Y.

[F3755–F3763](../Akita/RaisedClock.lean) and the [axiom audit](../../bench/akita-opening-chain/results/raised-clock/axioms.log) prove the two fixed-point identities and the arithmetic for the revised grid including uniform recovery from the two short products.

[O0259](../observations/O0259-raised-clock.md) favors the original wide primes at gain 16 with a 13-bit contract. It has the same total output lengths as the two other code widths tried, and its short product cap leaves sufficient room even at p≤2²⁵. A full implementation must check this higher ceiling with that smaller cap.
