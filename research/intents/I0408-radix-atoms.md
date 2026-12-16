---
id: I0408
from: [I0306, I0308, I0311, I0406, I0407, F2156, F2720, F2722, F2723, E02818, E02820, E02821]
keywords: [signed decomposition, BF16, carry, nearest integer, radix 24, Akita, scalar optimization]
---

# Can another signed expansion beat the greedy approximation?

For arbitrary real x and budget n, minimize |x − (a + 24b + 576c)| over all integer triples with |a| + |b| + |c| ≤ n. The [signed step](I0407-greedy-radius.md) gives the minimum exactly, even for budgets too small to reach the nearest grid point. In particular clipping the ordinary expansion independently at each place can miss the optimum.

For an integer target z of finite cost, normalize the sign so z ≥ 0. A low or middle digit of magnitude at least 13 permits a carry, saving at least one unit while preserving z. Otherwise reduce the remaining mass with the following choices.

- At 1 through 12, subtract 1. If the low digit is nonpositive then z = 12 and 11 units suffice for the remainder.
- At 13 through 300, subtract 24. If the middle digit is nonpositive, it is either −12 with high digit 1 or the boundary z = 300 represented by (−12, −11, 1). In the first case replace the upper two places by (11, 0). In the second use (12, 11, 0) for 276.
- Above 300 the high digit must be positive. Subtract 576. A change of sign after any subtraction is harmless.
- At zero all further errors vanish.

Thus the iterated nearest distance takes every affordable code to zero. Nonexpansiveness then proves the matching lower bound for every real target, including unrounded BF16 times a power of two. The statement allows repeated units, signed carries and arbitrary high digits. Additional per-digit restrictions require a new proof.

## One possible use

Fourteen public digits −12 through 11 span an interval from −12S to 11S, S = (24¹⁴ − 1)/23, by translating ordinary base-24 digits. This contains all centered representatives for 2⁶⁴ − 59. Three weight places and fourteen input places occupy exactly sixteen product lanes. A mass of 2730 gives a maximum of 32760 at every coefficient for the [aligned action](I0306-digit-axis.md). The cap is necessary for a full independent symmetric box by [I0308](I0308-unit-windows.md). Actual masks obey additional relations. Use this as a sufficient condition for them.

[F2724–F2727](../Akita/RadixAtoms.lean) and [axioms](../../bench/akita-opening-chain/results/radix-atoms/axioms.log) check the descent, optimality and capacity arithmetic. No field or security claim follows from a signed integer cap alone.
