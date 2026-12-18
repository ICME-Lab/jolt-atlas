---
id: I0692
from: [I0267, I0268, I0446, I0522, I0657, I0684, I0686, I0690, I0691, F3039, F4768, F4791, F4826, F4828, F4829, F4833, F4839, F4843, E04845, E04879, E04880, E04883, E04884, E04885, E04887]
keywords: [normalization, redundant radix, honest witness, simultaneous rounding, full alphabet, active endpoints, low residual, completeness]
---

# Can every exact direction supply short digits?

A [short moment](I0691-coarse-moment.md) can certify some rows with a margin independent of every scalar except the chosen center and public parameters. Find the exact price of constructing both digits around the true scale, even when a coordinate lies at a half tie. Separate the high range for the interior rule from the larger one used to cover all rows.

For an admitted integer target A, p/q>0 and direction h let S=‖h‖². The ideal high digits yᵢ=2K(qXᵢ−phᵢ)/p satisfy |yᵢ|≤K and ⟨h,y⟩=K(A−S). Use [balanced adjacent choices](I0690-bounded-digits.md) in a signed alphabet. Check how much room the low digit needs and whether changing which factor of the stride product stays fixed helps.

## Honest alphabets

For |hᵢ|≤H take

    |2(p−cq)|≤q,    |p−2BKq|≤Cq,    2V≥H+C+2B.

If the ideal digits fit [−U,U] for U≥1, use the gap criterion with tolerance T. It gives adjacent choices with |p uᵢ−p yᵢ|≤p and |K(S−A)+⟨u,h⟩|≤T. The virtual lᵢ=Xᵢ−chᵢ−Buᵢ satisfies

    p q lᵢ = p(p−cq)hᵢ+(p−2BKq)(qXᵢ−phᵢ)+Bq(p yᵢ−p uᵢ).

The three costs in unscaled units are H/2, C/2 and B. [F4844–F4848](../Akita/CoarseAuthor.lean) give the result and show that U=K, T=⌊H/2⌋ cover all honest directions within the stated scale and code bounds. A shorter high range requires a separate fit test. The sufficient low width need not be minimal.

## The choice of fixed factor

Take c nearest p/q. For a fixed positive C and a bound M on the other factor assume C≤p/q<(2M+1)C. At the lower half tie the other factor rounds to one. At the upper half tie it would round to M+1. [F4849–F4852](../Akita/CoarseStride.lean) show that the deviation of c from the product is at most C by integrality.

| Fixed | Other factor | Enough for 2V | Constraint at the reader |
|---|---|---|---|
| K | B nearest p/(2Kq) | H+K+2M | B may vary in the local linear relation |
| B | K nearest p/(2Bq) | H+3B | K may vary in the mixed projection and high bound |

For H=8192, fixing K=32767 and allowing B≤40000 requires at most V=60480. With B=18000 fixed the bound becomes V=31096. When M=32767 this second choice covers 18000≤p/q<1179630000. Both digits fit signed 16-bit words there. A range allowing −32768 must be priced at radius 32768 or exclude the extra endpoint in a separate way. The upper limit differs between the two examples. At the larger scales a wider high word or a different split can be necessary.

These are existence statements about the signed digits. The reader still needs to authenticate the output, each interval, any varying public or private factors, and the exact answer at the edges.
