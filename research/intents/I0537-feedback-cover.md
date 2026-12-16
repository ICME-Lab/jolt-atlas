---
id: I0537
from: [I0001, I0268, I0392, I0417, I0449, I0482, I0510, I0512, I0514, I0527, F1737, F1749, F3039, F3061, F3447, F3448, F3459, F3463, F3548, F3549, O0225, E03621, E03624, E03758, E03759, E03760, E03761, E03763, E03764, E03766]
keywords: [Gated DeltaNet, fixed dictionary, independent rounding, variable divisor, weak opening, displacement bit, signed byte, affine projection, exact cover]
---

# Can one fixed dictionary preserve every innovation divisor?

A single stride with 512 choices fits very few of the [original divisors](I0514-packed-feedback.md) even with an additional scale. Changing that divisor had a measurable [numerical cost](../observations/O0225-packed-feedback.md). Return to the [translated pivot](I0449-radius-pivot.md). A translation can vary by gate while keeping the alphabet fixed.

## Replace a line by two translated copies

Let B=65536. Use the [25+23 recurrence](I0512-pair-clock.md) with positive divisor index g≤256. At gate zero suppress both key and drive and take g=1. Write the biased innovation and post-write query remainders as

    R=m+65536g−131072g U
    S=l+e U+4194304−8388608 Y.

Here l is the read before the write and e includes its entire current coefficient. Choose a byte j, bit b and seven-bit digit t, all unsigned. Set C=256g, W=B+255C and T=257C−B. Require ordinary low words

    0≤x=R−Cj−Tb<B
    0≤z=S−Bt<B.

The first bank fills [0,W) because C≤B. The second fills [T,T+W) and overlaps the first in 2(B−C) integers. Their union has length 512C. At g=256 the two banks just touch. The second digit family fills [0,128B). This gives independent nearest rounding with upward ties, including at negative numerators, in the intended chronological order. A representation of a given remainder need not be unique.

More generally, for 2≤M≤B+1, every width D between B and 2MB works. Take C=min(B,floor((D−B)/(M−1))), W=B+(M−1)C and T=D−W. If clipped, T≤MB=W. Otherwise T<M−1≤B. For D=2MC and B≤(M+1)C the simpler affine displacement above applies. See [F3605–F3611](../Akita/FeedbackCover.lean) and [their axiom audit](../../bench/akita-opening-chain/results/feedback-cover/axioms.log).

## Charge every occurrence

Bind the three centered coordinates (j−128,b−1,t−64) with the codes before any matching challenges. The full tuple dictionary has 65536 entries. Under [the common weak certificate](I0527-weak-pairs.md) with aligned words, L≤255 and Z≤262143, mix the coordinates with radix 2²⁰. All physical positions, including padding, must match. For other root parameters recheck the discrepancy bounds or use fresh tuple checks. Charge the table, its counts, fresh class and pole trials, and openings. Together with two virtual low words there are three range occurrences per pair, with three short early coordinates in place of one packed middle word.

For weights p,q the low read is

    p(R+B b)+q(S−B t)−256p g(j+257b).

Reduce the product involving the row gate on the Boolean addresses before replacing its inputs by multilinear evaluations. The projection has no nonlinear return from the tuple. Lifting the original equations still requires preliminary code bounds and independently bounded prefix reads. First lift R and identify U. Then use that U to lift S. Authenticate the gate, clock, key and query too. The interval proof alone supplies none of those costs or certificates.

Can two early coordinates suffice? At the largest width the 65536 axis-aligned B by B boxes have exactly the target area. The possible starts form a full grid there. A common affine parametrization of that grid must still reach all four extreme corners on each smaller rectangle. Explore which hypotheses force a single stride again and how much a sparse public displacement would cost. See the [replay](../observations/O0246-feedback-cover.md) for the separate effect of changing the key radius.

[Four boundary strips](I0538-five-strips.md) allow just one early word. An alternative is a 512-slot first bank with a [sparse top flag](../observations/O0247-five-strips.md). Its flag cost depends on the common power of two and tie orientation. A 513-slot bank removes the flag entirely using the stride 128(2g−1), at the cost of representing a ninth magnitude bit with both signs.
