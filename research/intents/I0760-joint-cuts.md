---
id: I0760
from: [I0371, I0754, I0758, I0759, F0784, F0920, F2560, F2561, F2562, F5611, F5631, E05369, E05371]
keywords: [two point, private prefix, division free, overlap, repeated block, tensor weights]
---

# Can a private label cut absorb both terminal points?

In [the sequential tables](I0759-sequential-reads.md), the key leaf tests the same coefficient against a key point and an owner point. A block of p=2ᵃ physical rows at block q appears in m consecutive copies at key blocks k through k+m−1. Write x,y for the low and high owner coordinates and r,s for the low and high key coordinates. The class-local block index c used by a private prefix may differ from q and k.

The high factor is the product of χᵧ(q) and the prefix difference on s between k+m and k. The low test is

    Σᵢ₌₀ᵖ⁻¹ χₓ(i) χᵣ(i) mask(top,bits,p c+i).

For each low bit take (l,h)=((1−x)(1−r),x r). Start with the state of all higher digits at c. Consume the low bits from most to least significant. At private digit b set

    P′ = (l+h) P + l b E
    E′ = (l(1−b)+h b) E.

The coefficients need no division and the two coordinates can have zero overlap. The same formula should work for any rank-one tensor of low weights. Choosing (1−x,x) recovers one evaluation, and (1,1) gives a sum. The high state and low recurrence must use the same bound base digits even for malformed encodings. If the digits are private, the arithmetic of these recurrences must itself be checked. Compare one trace for a batch of blocks with a direct lane per record and with public cut lengths. A small verifier recurrence does not make the digits public.
