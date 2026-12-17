---
id: I0626
from: [I0001, I0167, I0217, I0256, I0351, I0358, I0597, I0600, I0604, I0607, I0613, I0622, O0032, O0069, O0103, O0302, O0312, O0330, F1662, F2445, F2449, F2450, E04468]
keywords: [range argument, Akita, GKR, histogram, binary counts, random dummy, partial digits, high multiplicity, early trace, Qwen3-0.6B]
---

# Can the same early trace absorb the last public range histogram?

The [shorter prefix](../observations/O0330-priced-gaps.md) still includes 65536 unweighted counts occupying 262144 bytes independent of length. Reopen the [six original tables](../observations/O0032-multiplicities.md) and the [Maverick commitment](../observations/O0103-binary-trace.md) with [random dummies](I0351-dummy-digits.md). Keep every range word in its current order, including its padding. The early signed trace now occupies 470 of 512 planes. Its commitment precedes both poles. Count all the coarse and folded words before building that commitment. The new planes are independent of the later weighted dictionary.

## A capacity for every shape

At a padded height n in {16,32,64,128,256,512,1024}, use b=min(32,n/2) low binary digits per frequency. Place bit j of key i at index 65536j+i in the new planes. The address is global, including rows beyond the input height. This uses min(32,2048/n) planes of 1024n values each. They contain raw zeros or ones. They are not range words themselves. Record the public high part hᵢ=floor(countᵢ/2ᵇ) only for n=16 and 32. Put one mark at i+Σₖ≤ᵢ hₖ in 131072 bits. Decode exactly 65536 marks in order. Zero trailing positions and the population test fix a single encoding. The total upper count is at most 65536 since the original padded mass N is at most 2²⁴ for b=8 and 2²⁵ for b=16. At b=32 take hᵢ=0. The largest shape has 960·2²⁰ words, the others 1024·1024n.

Let H=2ᵇ Σ hᵢ and D=65536(2ᵇ−1)+H. Enforce H≤N≤D in integer arithmetic. In particular N exceeds the low capacity by 65536 at n=16. A public claim with all zero high parts there is impossible. For honest counts the bound follows pointwise by Euclidean division. At every admitted shape D<2⁴⁸.

## Keep both affine copies

After binding the trace and any high terms, draw two pairs (z,u) in a single four-element challenge. In each trial compare the product over the N occurrence words v with the table using

    (z−u)^(D−N) ∏ᵥ (z−v)
       = (∏ᵢ (z−i)^hᵢ)^(2ᵇ) · ∏ⱼ Gⱼ(z,u)^(2ʲ)
    Gⱼ(z,u) = ∏ᵢ [z−u+cⱼᵢ(u−i)].

The digit commitment is binding before both trials. Each public high copy is a digit one in [F2449](../Akita/DummyDigits.lean). No inference depends on a canonical decomposition of a dishonest count except for the total multiset of keys. The tests force Booleanity and multiplicity together, conditional on correct reductions and a common fixed input. For uniform independent elements in an extension of size q, F2450 charges D²/q² for a fixed bad table. The increased degree and the use of both random variables matter. Keep all original nonzero occurrence checks. Fail closed on degenerate poles. Do not divide out public or dummy factors in the verifier.

Bind all 2b table roots and mix by a fresh point of length r=1+log₂ b. Descend sixteen product levels with r through r+15 coordinates, retaining the trial and digit axes. The first layer starts from a vector, without the old two-endpoint shortcut. Remove the final lane axis to interpolate z and u. The terminal value minus z̄−ū is a single linear functional of the digits. At index i=f+1024h, h=(pn+t) mod 64 for plane p and time t. The coefficient is the equality weight times ū−1024h−f. It has two separable terms. Weight h and f at the original integer cells before folding. Mix the resulting equation with an independent coefficient after all compared endpoints are fixed. Use the existing signed trace reduction and the same Akita opening.

## Price the change

The additional per-lane bytes excluding native openings should be 16(2b+3(16r+120)+32) plus 32 per added trace plane. These are 64 roots, 216 cubic rounds, 32 children and two extra trace pairs at n=1024. A paired proof transmits the shortened public prefix once. It pays the extra reduction twice. Compare the two full device programs at identical policy, history and lane count. Include extra memory, the cost to verify upper terms, application challenges and negative tests. A bound on two true products says nothing about fabricated root vectors, their descent, Fiat–Shamir or the security of the three openings by itself.
