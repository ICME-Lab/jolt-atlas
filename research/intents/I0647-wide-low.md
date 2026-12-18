---
id: I0647
from: [I0268, I0447, I0544, I0545, I0611, I0620, I0636, I0637, I0645, F1749, F4099, F4421, O0344, O0350, E04629]
keywords: [wide denominator, virtual low, overlapping digit, Q40, shared alphabet, high word, signed source, direction]
---

# Can the vocabulary interval also absorb the high direction bits?

At Q40 many divisors exceed 2³². On the [4B and 0.8B panel](../observations/O0344-scale-covariance.md), the exact comparison of Q12 tied weights already favors wide lows through 20 bits. Reserve the same marked alphabet for the direction proof. Preserve the previous integer function, ladder, crossing and moments. The signed direction has a [separate representation](I0646-shifted-row.md).

For B=65536 write m=B·a·b, d=B+(m−1)c with 1≤c≤B. The original biased remainder is cU+L for U in [0,m), L in [0,B). Let v=U mod a, u=floor(U/a) mod B and e=floor(U/(aB)). Replace the residual by

    R = ac(u+Be) + l,     W = B+(a−1)c,     l = L+cv.

Store one unsigned word u and a small high e<b. Use a=2^min(k−16,w−16) on bands k>16 with a w-bit dictionary. Then W≤2^w. Check the two virtual expressions l and l+2^w−W in that dictionary and check u at ordinary width. This exchanges the roles of upper and lower complements in the regular direction check. The biased range stays exact if all intermediate intervals overlap and the outer endpoints coincide. Recover a valid original pair for arbitrary admitted words, including c=B.

Keep measuring alphabet multiplicities after moving two entries per wide coordinate. In particular the count budget of the [merged range table](../observations/O0342-merged-words.md) may change. Include the dictionary mark, constant terms and the new stride wherever a linear form touches the decoded residual. Compare public high bits, sparse private words and larger w for the remaining bands. Reducing communication alone need not reduce work.
