---
id: I0287
from: [I0001, I0144, I0175, I0180, I0264, I0266, I0272, I0274, I0277, I0285, I0286, F0058, F0114, F0655, F0976, F1829, F1830, F1831, F1861, F1865, F1868, F1968, E02339, E02340, E02347, E02348, E02349, E02350, E02351, E02352]
keywords: [attained maximum, signed residual, exceptional symbol, integer lift, radix, parity, alphabet diameter, optional marker, Akita]
---

# Can the mark on a maximum check just one signed word?

A hidden maximum needs both a nonnegative gap at every live key and an actual occurrence attaining zero. The [first optional mark](I0277-marked-maximum.md) gives both members of a pair a coefficient involving the score difference. Put the mark only on the second member. For the same signed word per pair, move the optional encoding of zero to an extreme point of the first alphabet. The mark weight will depend only on a public row coefficient and that word. The weighted exponential still requires its own full read.

## Establish attainment without an integer maximum

Let D=m−s in the field with s the actual pair score and m an arbitrary committed maximum candidate per row. A stored short word gives a pair (a,b) linked by

    a+v b = a₀+v b₀+uD,   u ≠ 0.

Require membership for both keys. Let a₀ be the largest integer key in their entire common alphabet. Give b₀ an indicator δ and the exponential of a zero gap. Take the [affine column test](I0286-affine-lookup.md) with the weight t=χᵢ+a₀−a on b only. Here χ is a fresh row equality vector with the sources fixed first. Set the projected target to Σlive rows χᵢ. Set the other, unweighted marker target to the number of live rows. Its count includes a and b. Any use of labels requires a single unambiguous lift of each alphabet element.

Let cᵢ count the b marks on row i. Let L be the integer sum of a₀−a on all b marks, including every row. Before sampling the row point the discrepancy polynomial is

    L + Σlive rows (cᵢ−1)χᵢ.

If it vanishes identically, each live Boolean corner satisfies L+cᵢ=1 as an integer provided L+cᵢ is below the characteristic. All cᵢ zero would give L=0, contradicting the same equation on any live row. Hence L=0, each row has one mark and every marked a is a₀. This use of nonnegativity and support avoids [the constant cancellation example](../Akita/RowCheck.lean). For n row bits an incorrect count or slack survives with probability at most n/q under the stated uniform field draws. Padding can have zero count and zero target. A sufficient lift bound is the number of live pairs times the alphabet diameter plus the maximum row length. Use all pairs for this estimate, before proving uniqueness.

Each marked pair forces m=s in the field. This identifies the integer maximum candidate with an actual score before reasoning about integer differences. Now decode every unmarked pair. Tied maxima can keep using the ordinary zero. The total marker test also excludes every first-key marker once one second-key marker per live row has been established and the total number of symbols is below the characteristic.

## Two integer procedures

| Quantity | Q10 | Clipped comparison |
|---|---:|---:|
| First key a | B r | 32768 k |
| Second key b | D−r | 2(D−295296)−k |
| Ordinary alphabet | B times [0,B) | [I0274](I0274-gap-alphabet.md) |
| Extra key b₀ | 1−B | −656126 |
| Largest first key a₀ | B(B−1) | 2147418112 |
| Marked r or k | B−1 | 65534 |
| u, v | B, B | 65536, 32768 |
| Total alphabet size | 65537 | 35204 |

For Q10 take B=65536. Store r−32768. For the ordinary code use r=D mod B. Then b=B⌊D/B⌋. Recover the table index by dropping four further quotient bits. On a marked zero b=1−B and r=B−1. The same integer construction works at every radix above one, with a suitable source width. Full coverage is for 0≤D<B². A new model must justify the needed score bounds separately.

In Q10 the prior envelope |D|≤2⁵⁴ does not justify directly lifting BD against a 64-bit prime. One proof uses the total mark count to exclude a=1−B. Cancel the nonzero B and lift r+b=D. Another uses p=2⁶⁴−59. Write a+B b−BD=pℓ with |ℓ|≤65. Modulo B either 59ℓ or 59ℓ+1 is a multiple of B. Only the former with ℓ=0 works. Both arguments include arbitrary submitted field keys. They do not trust message storage as a range proof.

For the clipped rule store k−32768. Keep the earlier two widths of ordinary intervals. The new symbol is below the least ordinary key, and its product with 32768 cancels the largest first key to give the required constant. After attainment the small lifted equation excludes the extra key on the first side by divisibility. Reuse [the two-width decoder](I0274-gap-alphabet.md) on every other pair.

## How much room does a second zero require?

B² different input values and a second encoding of zero need B²+1 distinct pairs whenever the pair determines the gap. A shared alphabet therefore needs at least B+1 symbols. For ordinary keys c+h·[0,B) in both roles with positive integer step h and the same affine digit equation, the maximal first key requires

    h(B−1)+B(b₀−c)=0.

Consequently B divides h, and the distance from the largest key to b₀ is at least B²−1. Q10 attains both minima. A common translation can fit the integer alphabet exactly in signed 32 bits, with the equation, pole and label map translated too. This places no larger width on the original signed Akita word. A single extra field bin can be bound before both poles while retaining 65536 ordinary positions in the table reduction.

[F1972–F1989](../Akita/ExtremalMark.lean) and the [axiom checks](../../bench/akita-opening-chain/results/extremal-mark/axioms.log) cover the arithmetic, projection risk and restricted optimality. The price of the extra key, affine lookup and the rest of the causal proof remains relevant. In particular a smaller score contribution to a weight does not eliminate the need to prove the score in b.
