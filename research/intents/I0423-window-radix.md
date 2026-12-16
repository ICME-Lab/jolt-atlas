---
id: I0423
from: [I0001, I0267, I0268, I0399, I0400, I0401, I0414, I0415, I0417, I0421, I0422, F0124, F1737, F1749, F1755, F2687, F2762, F2763, F2789, O0147, O0148, E02935, E02936, E02942, E02947, E02949]
keywords: [Gated DeltaNet, mantissa precision, expiration, overlapping intervals, typed lookup, projection, fixed radix, Akita]
---

# Can a shorter history buy precision with the same three range tests?

For [the gated innovation rule](I0417-delta-innovation.md), use L=128 and J=256. Write p=2^W and choose pH=2¹⁷. Then

    H ≤ s ≤ 2H,     D=J L² p s=2²² p s,     2³⁹≤D≤2⁴⁰.

F2853 verifies the range and divisibility by 4096. W=12 allows H=32. W=9 allows H=256 and W=8 allows H=512. Shorter history can lose information. [The two-word clock](I0422-compact-clock.md) controls the fractional phase, leaving mantissa rounding and expiration to compare. The old causal prefix allowance at W=12 cannot simply be used unchanged at W=8.

## Arbitrary integer mantissas within the range

Apply [the overlapping interval result](I0268-interval-stride.md) F1749 to intervals of width B² with B=16384 and q=4096. Since D is divisible by q, set C=(D−B²)/q, an integer in [1,B²]. For a proposed rounded quotient o of N/D take

    X=N+D/2−Do,    0≤h≤4096,    0≤a<B,    0≤r=X−Ch−Ba<B.

The union of the translated intervals [Ch,Ch+B²) covers exactly [0,D). In particular h=4096 must be available. Every h and a is individually tested and r may be virtual. The only variable row product after projection with weights w is

    4096 Σ w r = Σ w (4096N + 2²⁸ h − 2²⁶ a) + D Σ w (2048 − 4096o − h).

The power of two is invertible in the field of order 2⁶⁴−59. The scale cancels in the soundness proof by reconstructing the integer e=r−D/2+Ch+Ba and applying the actual congruence. F2854–F2857 and F2860 show these identities and the bridge to the [causal lift](I0400-delta-lift.md). Keep the independent signed quotient bound and the condition |N/D|≤6400000 on the genuine input from earlier lifted steps. Reuse the actual D in every row projection. Charge source commitments for h,a, range tests, typed labels, quotient, joins, linear combinations and sums across the value axis.

## What is saved

| One such quotient | Early residual words | Range reads | Distinct typed rows | Power-of-two catalog |
|---|---:|---:|---:|---:|
| [I0417](I0417-delta-innovation.md) at W=12 | 2 | 3 | 58112 | 65536 |
| Fixed stride family | 2 | 3 | 20481 | 32768 |
| Smaller D, construction below | 1 | 2 | 98305 | 131072 |

F2859 excludes two isolated 16-bit reads for D>2³² if a deterministic decoder of those two labels alone must cover the full remainder interval. F2861 excludes a typed catalog of size 16384 for two low and one high digit at D=2⁴⁰. With low and high counts B,T, capacity B²T is at most 4(B+T)³/27. The construction reaches the minimal padded size within this class. This says nothing about smaller actual supports, packed checks across multiple quotients, table sharing, extra advice or unrestricted proof systems. Power-of-two padding is a comparison convention. Akita openings, batching and competition with other lookup types can change the actual cost.

At 65536<D≤2³¹ divisible by 32768 take q=32768 and C=D/32768−2. F2858 gives one source h in [0,32768] and a virtual remainder in [0,65536). This needs different inference precision, for example W=5,H=8 with the same L,J. It trades a larger static dictionary against fewer tests on every channel. Count both costs. The change in model quality requires its own decision.

See [Lean statements](../Akita/WindowRadix.lean) and [axioms](../../bench/akita-opening-chain/results/window-radix/axioms.log).

The [finite-window contraction](I0467-band-energy.md) makes the mantissa endpoints matter even when the projected divisor and the number of digits are unchanged. At W=9,H=256 use [256,510] or [257,512] for that guarantee. The [59-step example](../observations/O0185-band-energy.md) excludes universal nonnegative energy for the canonical [256,511]. Both the original and canonical tables remain options when using only the causal lifting bound.
