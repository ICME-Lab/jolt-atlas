---
id: I0447
from: [I0268, I0398, I0417, I0420, I0423, I0424, I0446, F1737, F1749, F2854, F2856, F3026, F3039, F3041, F3043, F3044, F3045, F3046, E03157, E03158, E03159, E03162]
keywords: [radius quantization, RMSNorm, Gated DeltaNet, mixed radix, shared divisor, threshold, virtual low, integer lift, Akita]
---

# Can the two adjacent divisors share the same Akita range layout?

An arbitrary pair of divisors near 2^48 could require two comparisons on high digits or a branch per channel. The [crossing](I0446-radius-crossing.md) changes the arithmetic to make the entire divisor sequence an admissible family for [overlapping intervals](I0268-interval-stride.md).

## Units

Take the unrounded integer post-write numerator X, divided in the old read by D with 2^39≤D≤2^40 and 2^22 dividing D, as in [I0423](I0423-window-radix.md). Take G=g sᵥ from 512 through 2^20 for the integer gain g and the physical V scale sᵥ. With the factor 1/√128 on the query, X represents X/(DG√128) at the input of the real output norm. Add to the integer vector the scalar

    e = D G · 536871 / 2^22.

At radius 2048√128 this is equivalent prior to direction rounding to RMS epsilon (536871/(128·2^22))², close to 10⁻⁶. Use this explicit arithmetic for the comparison. A different query convention needs a different scale. [F3047](../Akita/RadiusDigits.lean) supplies integrality and both inequalities required by F3045 given a vector-energy bound on the 128 integer inputs. Establish the vector bound before using the field lift.

## Two or three words

Write B=65536, q=B−1 and d for the largest divisor on the crossing row. The scale D of the recurrence has already been absorbed into X and e. A channel divisor Dⱼ here is d or d−q. Set

    A = B when d≤B², otherwise B²,
    m = 0 when d≤B², otherwise B,
    Cⱼ = (Dⱼ−A)/q,
    Yⱼ = Xⱼ + floor(Dⱼ/2) − Dⱼ zⱼ.

F3048–F3049 give 0≤Cⱼ≤A and the equivalence

    0 ≤ Yⱼ < Dⱼ   iff   Yⱼ = Cⱼhⱼ + m aⱼ + rⱼ,    0≤hⱼ,aⱼ,rⱼ<B.

At d=B²+q the lower stride is zero. This is a valid case. The middle word can be omitted when m=0. To claim an actual byte saving, separate those rows without introducing a private unchecked scatter or charge the full allocation.

F3050 proves both directions of the signed relation over the actual Akita field 2⁶⁴−59. The numerator is bounded by 5000000·2^40. The code is independently signed with magnitude at most 32768. The absolute difference between the two integer sides is strictly less than the modulus. Requiring both sides to fit below half the modulus would be unnecessarily restrictive. The next pivot numerator is the same and the new code magnitude is at most 23171, so the same test works there. The width for its lower divisor is still selected using d.

## Projected cost

F3051 leaves the expression

    q rⱼ = q(Xⱼ + floor(Dⱼ/2) − m aⱼ) + A hⱼ − Dⱼ(q zⱼ + hⱼ).

For a row projection w combine the last product using the global d and a prefix correction at the pivot. The parity of d also selects floor(Dⱼ/2) on either side. The projected Xⱼ coefficients remain the [two interval reads](I0398-delta-band.md) on the real channels. The epsilon column, selected pivot reread and radius sum require their own reductions. In particular charge any nonseparable request introduced by the pivot. For an authenticated code the square sum is below 129·32768². Replacing a check of much larger input squares by this small output norm is the main mathematical change. Lift value norms separately.

## Current assessment

The [five checked theorems](../../bench/akita-opening-chain/results/radius-digits/axioms.log) cover the stabilizer and residual arithmetic. For a given row the result uses no more residual word tests per channel than the older read in I0423, even with normalization. This excludes the extra coordinate, pivot, gate, row and code checks. The full arithmetic still needs a vector-energy certificate, evidence about quality, the rest of the proof and a measured cost comparison.

The [short pivot interval](I0449-radius-pivot.md) replaces the separate raw reread above by a correction using early operands. It also handles k=0 by a different certificate for exact energy. The [squared share method](I0450-radius-envelope.md) now supplies a conditional joint input bound. Actual binding of the scalar selection and words to the windowed computation is still required.
