---
id: I0769
from: [I0199, I0732, I0734, I0749, I0751, F1295, F1296, F5508, F5585, O0403, O0404, O0412, E05434, E05435, E05436]
keywords: [paired sites, fraction leaf, ordered gap, signed multiplier, short scaling, carry, CUDA lanes]
---

# Can both threads write the first two fraction coordinates?

One lane of each adjacent pair in the 4B site writer currently computes two cross products, a denominator and sometimes a product of weights. The other lane already has a key and weight. The [earlier lane split](I0751-gate-lanes.md) concerned the descending passes. Consider the ascending leaf construction.

Give each thread its own weight times the other denominator. Sum by exchange. In the other product the odd lane forms the denominator, the even lane the weight product used by [I0749](I0749-scalar-leaf.md). The even and odd lanes now write the numerator and denominator at adjacent addresses. Retain the optional weight product only where the row-prefix formula is unavailable. Include padded sites and the dynamic zero selector.

For a structured rectangle use a common marked pole z. Sort the gaps and their associated weights as (l,a),(h,b) with l≤h. Then

    N = (a+b)(z−h) + (h−l)b
    D = (z−l)(z−h).

Each lane has one general multiplication with the same second operand. The correction uses an unsigned 17-bit multiplier. This equality also covers ties without division. The sorting is only a local arithmetic shortcut. Cached indices and all terminal reads must keep the original order.

## Two half words

For k<2³², set u=lo(x)k and v=hi(x)k+hi(u). Reassemble r=lo(u)+2³²lo(v). A biased correction of 59(hi(v)+1) fits 38 bits. When k<2²⁶ it fits 32. The same cut as [F5508](../Akita/Fold59.lean) works for the larger correction. For signed int32 factors form the magnitude in unsigned arithmetic and negate the coefficient modulo the prime, admitting the noncanonical representative p only inside this product. The most negative int32 factor must be included.

Compare the assignment change alone, the structured alternative and the smaller products on the signed up activations and word-pair sums. Preserve all nonce, field, claim and verifier data.
