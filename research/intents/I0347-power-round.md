---
id: I0347
from: [I0001, I0144, I0243, I0264, I0268, I0285, I0327, I0335, I0345, I0346, F0648, F1723, F1755, F2313, F2353, F2355, F2419, F2420, E02606, E02607, E02608, E02612]
keywords: [row denominator, geometric comparison, signed division, parity, negative ties, virtual high digit, quantized attention]
---

# Can one short digit per row support all rounded channel outputs?

In a row let Z be the sum of the exact nonnegative integer weights and N be the weighted sum for one channel. Assume a positive denominator. The specified output o is floor((2N+Z)/(2Z)). An upper cap Z≤H W is public. Use an even radix W. In the field define

    d = early low digit of Z−1
    h = (Z−1−d)/W
    ε = (d+1) mod 2
    2x = 2N + (1−2o)Z − ε.

The low digit is the only new early per-row word. Check d in [0,W) and h in [0,H). The high operand comes from the same Z as the equation on x. There is no independent advice for Z, h or ε. Fix every nonlinear function on this virtual data before the power challenges, with an arbitrary deterministic extension off the digit domain. The eventual digit check must use the same expressions. Membership is a proof obligation even for a small Akita source.

## Why this implements the signed rule

[F2422–F2427](../Akita/PowerRound.lean) give the exact equivalence. The digit check and a small integer lift force d+Wh=Z−1. Thus ε is the parity of Z. The equation for x is the [one-sided remainder](I0268-interval-stride.md) N+floor(Z/2)−Zo. The decoded key belongs to [0,Z−1] exactly when o is the required quotient, including negative ties. The formal caps are 0<Z≤2²², |N|≤2⁴⁷, |o|≤2²³, HW≤2²² and characteristic at least 2⁵⁰. The numerator and output caps must follow from authenticated inputs or separate proofs. Rounding by a different rule may require a different key.

## Which information survives?

Use the [weighted comparison](I0346-power-lookup.md) with m=Z−1, L=K=HW−1 and a dictionary of HW consecutive field keys. There is one early histogram of the complementary slack, one late histogram of field weights and one occurrence per live channel. The first histogram may encode short counts if its capacity supports the honest counts. The second needs full challenge-dependent values. A single occurrence can still cost more than a plain product leaf. Both histograms must be bound with Akita.

Both powers of m factor on the small digit alphabets as r^d (r^W)^h. After projection their coefficients only need to be summed over channels of each row. Reducing them and ε to a small lookup leaves a linear coefficient on h. It contributes to the original row weight sum and a linear form of d. This ordering is essential because the digit proof itself produces that coefficient.

[F2428](../Akita/PowerRound.lean) factors the Q10 cap into 512 by 254 and the clipped cap into 2048 by 2048 at length 1024. The saving depends on the number of channels per denominator and the cost of a table proportional to the largest allowed Z. Neither the present cap nor a measured maximum is a model-independent requirement.
