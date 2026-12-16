---
id: I0494
from: [I0001, I0144, I0150, I0168, I0267, I0268, I0345, I0356, I0357, I0368, I0493, F0058, F0648, F0659, F1739, F1740, F1748, F1750, F1755, F2473, F2474, F2477, F3351, O0205, E03512, E03514, E03515, E03516, E03517]
keywords: [Q10 attention, exact rounding, shared divisor, sparse exceptions, virtual range, odd scale, interval stride, public defaults]
---

# Can a row scale replace the second check on every output?

The [overlap construction](I0267-shared-divisor.md) uses two windows. The [integer stride](I0268-interval-stride.md) shapes an interval and the [parity construction](I0356-parity-pair.md) saves a bit. Their combination can exploit the distribution of actual mean remainders. Keep the same Q10 weights, all positions, ties toward positive infinity, denominator d, numerator N per channel and output o. Use 127≤d≤130048 from a weight of 127 at an attained maximum and at most 1024 live weights.

## Ordinary scalar keys

Take B=65536. Report a row scale s in [1,517] and one bit e with e=0 for even s. Give a Boolean b for each channel, using a row default and a sorted subset of exceptions. Bind this information and the original sources before the range challenges. Test

    a = sd − B,                         0≤a<B,
    H = 2N + d − 2do,
    2y = s(H−e) − 2ab,                  0≤y<B.

Use one occurrence of a per row and one of y per channel. Both are virtual range keys. With |N|≤2⁴⁷ and even the [loose bound](I0493-rotary-rectangle.md) on o, both equalities lift over the original prime. Now 0≤y+ab<B+a=sd, so 0≤H−e<2d. The only possible false endpoint is H=2d and e=1. It would make s(H−e) odd. Thus 0≤H<2d, exactly the desired rounding. Dropping the guard on even scales can admit the wrong output. For example take d=1024, s=64, N=512, o=0, e=1, a=0 and y=65504. The correct output is one.

For completeness take s=ceil(B/d). For odd s take e=d mod 2. Then s(H−e)/2 is integral and in [0,B+a). The intervals [0,B) and [a,B+a) cover it. If y would be valid with either b, use the default. The exact cost in exceptions is the smaller of the counts below a and at or above B. This is sensitive to the row distribution and can be measured without a probabilistic model.

## Linear read

For arbitrary feature weights w the numerator still enters through the same feature projection. Use

    2⟨w,y⟩ = s(2⟨w,N⟩+(d−e)Σw−2d⟨w,o+b⟩) + 2B⟨w,b⟩.

The old weighted value identity can read o+b and retain o for the output projection. Reuse the actual row denominator and adjust the coefficient of its weight. This matters when the other interval orientation would reflect the numerator separately for each feature. Keep errors for the input checks, range argument and terminal authentication separate.

[F3352–F3357](../Akita/SparseMean.lean) and [their axiom check](../../bench/akita-opening-chain/results/sparse-mean/axioms.log) cover the scale, two directions, lift and projection. [O0206](../observations/O0206-sparse-mean.md) counts all rows on the ten inputs. The simple public format exposes information about d and the forced channel positions. The cost of this disclosure motivates testing hidden row coefficients and a bank of admissible masks. Wider weights, longer contexts and different ties need their own scale or an exact fallback.
