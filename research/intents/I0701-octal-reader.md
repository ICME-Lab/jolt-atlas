---
id: I0701
from: [I0001, I0310, I0529, I0545, I0657, I0697, I0698, I0699, I0700, F3669, F4936, F4943, F4944, F4950, F4999, F5006, F5010, F5026, F5032, O0370, E04971, E04972]
keywords: [fixed digit functions, octal lookup, affine reconstruction, positional decoding, endpoint copy, virtual low, mixed radix]
---

# Can the four octal functions decode complete signed rows?

The [common digit price](I0700-common-radices.md) certifies room for a fixed partition under every allowed approximation. Check that the resulting digit permutation recovers both outputs through the same four fixed functions of the first word, the pre-existing five functions of the second and the addresses themselves. The low source word must remain virtual, with both signed endpoint cases and no position directory.

## Result

Yes. [F5053](../Akita/OctalPacket.lean) proves both directions at the original 1024-coordinate scale band and input cap |Xᵢ|≤2⁶². [F5062](../Akita/OctalAffine.lean) gives the actual affine coefficients of a simultaneous read. For the two 16-bit addresses u,w and the 16-bit virtual low l the outputs are h and X=top+l. The third word contributes only to the source. No individual exceptions or additional signed flags travel with the addresses.

| A supplied address | Extra fixed functions |
|---|---|
| u | The four low octal digits |
| w | Its three low bits and the indicators for ⌊w/8⌋ equal to 8190 and 8191 |
| Either address, using one common dictionary | Eight functions, since the low octal digit is a linear combination of three bits |

This counts distinct functions under affine reading with the address available. It retains two evaluation positions. It gives no reduction in authentication cost by itself. In particular, the coefficients still depend on the public row plan and must accompany the appropriate weights in a [fold](I0529-prefix-terminal.md).

## Transpose the unused digits

Choose the least m≥2 with 2ᵐ≥b, which is at most 14. Set e=m mod 3, d=⌊m/3⌋, L=2ᵉ, C=8ᵈ, F=4/L and t=w mod 4. The [exchange](../Akita/RadixExchange.lean) gives

    r = t mod L + L (u mod C)
    k = ⌊t/L⌋ + F ⌊u/C⌋.

The inverse exchanges F and C. The exact ranges are 0≤r<2ᵐ and 0≤k<2^(18−m). A linear request αr+βk multiplied by LC becomes

    C (βt + (Lα−β)(t mod L)) + L (βFu + (CαL−βF)(u mod C)).

This is [F3460](../Akita/PackedFeedback.lean) applied to each word. The cleared identity works in any commutative ring. The [signed displacement](../Akita/RadixFold.lean) uses the same active digits with their step coefficients. [F5054–F5057](../Akita/RadixFeatures.lean) give the simultaneous reconstruction. The unused octal digits and high nibble enter only through the compensation term.

## Why a bounded lift suffices

In [F5044](../Akita/OctalFrame.lean) one may use any displacement d(r) with b dividing d(r)−vr and with a known interval. The bank contribution has zero displacement. At an endpoint of the bank all digits are forced, so the endpoint displacements agree. The [signed translations](../Akita/StripFrame.lean) then extend the ordinary range to both necessary half ties. The height budget from [F5031](../Akita/RadixUpper.lean) suffices for honest |h|≤8192. For arbitrary addresses first use |h|≤524288, lift the [actual totals](../Akita/WindowLift.lean) and only then apply the order-16383 comparison.

For αh+βX set D=bα+aβ. The part involving the exchanged digits is βr+Dbk after clearing b. The rest consists of D times the step sum, β times the bank and final stride, a public function of the branch, a constant and bβl. The total clearing factor is bLC. Direct division in a field needs this factor to be nonzero. [Integral interpolation](I0702-affine-dictionary.md) avoids that requirement. The [527-row check](../observations/O0371-octal-reader.md) suggested the counts 4, 5 and 8. They are now exact for arbitrary fixed affine readers of the complete decoder in fields with 2≠0.
