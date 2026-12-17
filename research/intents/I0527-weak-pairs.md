---
id: I0527
from: [I0001, I0115, I0216, I0321, I0358, I0368, I0472, I0473, I0475, I0480, I0493, I0496, I0497, I0514, I0516, I0524, F1468, F1472, F1749, F2478, F2482, F2544, F3199, F3236, F3237, F3239, F3242, F3257, F3368, F3459, F3460, F3463, F3527, O0188, O0208, O0225, E03511, E03703, E03704, E03705, E03706, E03707]
keywords: [Akita, weak opening, tuple compression, integer radix, shared range, exact rounding, signed source, base prime, histogram]
---

# Can a fixed base-field key authenticate several private digits at once?

Consider independent nearest rounding of two [24-bit remainders](I0496-short-pair.md). Keep each upper byte available for affine projections. For an unsigned shifted remainder r test the virtual low r−65536(u+128) against [0,65536). Do the same for s and v. Use one additional ordinary histogram occurrence with fixed key u+Kv against the 65536 balanced pairs of bytes. All sources must be fixed before any comparison. A successful coordinate recovery gives exactly the two scalar ranges. Check the underlying divisions by their own lift. The same construction serves [independent feedback](I0514-packed-feedback.md) with smaller alphabets of product at most 65536 and separate strides. It needs no nonlinear middle return and no [exception type](I0497-pair-types.md).

The trade is two short planes for one full early plane. This avoids the integer affine span obstruction by using four source coordinates including the virtual lows. Their membership uses three factors. One cannot just assume the declared signed source interval as a verifier conclusion. For an unconstrained field pair a shift by (K,−1) preserves the key.

## A sufficient certificate

Work over P=2⁶⁴−59. In each physical word write [a] for the coefficient image modulo P and Xⁿ+1. Use a power-of-two n at least four. On plane j suppose the [surviving root certificate](I0473-weak-checkpoint.md) gives [α]vⱼ=[Zⱼ], with ‖α‖₁≤L, ‖Zⱼ‖∞≤Z and α nonzero. Each match supplies integer table entries rⱼ of magnitude at most R. Then

    [α] · (vⱼ−[rⱼ]) = [eⱼ],     eⱼ=Zⱼ−α*rⱼ,     ‖eⱼ‖∞≤B=Z+LR.

Here * is integer negacyclic convolution. Require the same coefficient alignment on all matched planes. The [carrier restriction](I0475-orbit-divisor.md) permits stationary residue classes of a shared monomial embedding. Include all positions of the word, with separately constrained padding. With independent multipliers on identically indexed words one can instead multiply each certificate by all the missing multipliers. Multiply its discrepancy bound by their individual masses too. A prior centered bound can supply a discrepancy directly, with multiplier one.

For m planes use a positive integer K with B<K and B Σⱼ Kʲ<P for j=0,…,m−1. From pointwise equality of the mixed keys multiply by the common unit. Lift the zero combination of the eⱼ to integers. Reducing modulo K forces the first discrepancy to vanish. Divide and repeat. Cancel the unit only after this step. [F3544–F3549](../Akita/WeakPairs.lean) and [their audit](../../bench/akita-opening-chain/results/weak-pairs/axioms.log) cover the implications. The hypotheses allow any matched tuple dictionary within the magnitude bound.

| Planes | L | Z | R | K | Multipliers |
|---:|---:|---:|---:|---:|---|
| 2 | 255 | 1108343775 | 32768 | 2³² | common |
| 2 | 102 | 262143 | 128 | 2³² | independent |
| 3 | 255 | 262143 | 128 | 2²⁰ | common |
| 4 | 255 | 32767 | 128 | 2¹⁶ | common |

The alphabet budget is separate. Two bytes, three digits of widths 5,5,6 or four nibbles each use 65536 entries. The triple can also use three five-bit digits. Actual prices depend on recomposition, even for short signed sources.

## Keep a common last product

Use [fresh trials](I0368-tuple-classes.md) on (fixed mixed key, public dictionary class), for instance to keep the virtual lows separate from the short pairs. Both pole and class weight change between trials. With a public class the leaf difference is public, so the [secant correction](I0216-two-points.md) applies. Charge the extra dictionary, exact multiplicities, padding and their authentication. A private class needs its own proof. Controls include an extension-coordinate key for a base-field pair and fully fresh tuple slopes with an [ordinary scalar sibling](I0358-affine-copies.md). These can dispense with a weak-product certificate, at potentially different leaf and terminal costs. A fixed key can reuse both high coordinates linearly without proving their individual openings for each product occurrence. The joint linear terminal and any conversion to scheduled Akita openings still need to be paid for.

The arithmetic does not establish extraction, matching, security of the composed protocol or proof timing. Compare native signed roots and the alternative of changing the rounding basis itself.

[The standalone screen](../observations/O0240-weak-pairs.md) puts two byte planes close to one full plane at 2²⁰ in output witness length. Packed setup is still smaller. Radix room holds even across two independent multipliers in all three byte profiles. For four nibbles use [the opposite halves](I0531-half-keys.md) to fit the two-residue words at the smaller heights. Compare the cost of a separately encoded role with [weak tags](I0524-weak-tags.md) when there is room for an additional bounded displacement.

A [variable gate](I0537-feedback-cover.md) uses exactly one byte, one bit and seven query bits in the common-multiplier triple. The displacement lets the same tuple dictionary work for all 256 positive gate indices without changing the arithmetic.

[Prime-radix cancellation](I0549-prime-keys.md) now permits even the three independent six-bit products at the smallest and largest tested heights and two multipliers in the middle case. Apply the radix bound to the original discrepancy and the full field lift to the crossed discrepancies. Preserve the requirements on coefficient order and physical certificate.
