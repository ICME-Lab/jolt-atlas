---
id: I0428
from: [I0001, I0242, I0392, I0406, I0412, I0418, I0419, I0425, I0426, F2742, F2874, F2876, F2880, F2881, F2892, O0132, O0146, O0152, E02957, E02980, E02984]
keywords: [unrotated channel, partial RoPE, fixed point, paired gain, factor sum, rounding envelope, integer grid, Qwen]
---

# What can we buy with the unused rotation on three quarters of a head?

In the [two hybrid targets](I0392-qwen-targets.md), ordinary Q/K attention uses 64 rotary channels and 192 unrotated ones per 256-wide head. Under the [direct root rule](I0425-head-budget.md) a Q8 gain times the constant phase 256 effectively gives a Q16 coefficient restricted to multiples of 256. Use the same denominator and allow any integer coefficient in the already permitted numerator range. This changes only a public constant on each unrotated coordinate. One replaces an integer code divisible by 256 by a possibly denser constant. Fixed data, its authentication and arithmetic shortcuts can change. No new position table, quotient or projected lookup is needed for these coordinates.

## An objective including both output rounds

The two coordinates on a matched channel are raw inputs divided by their respective shaped denominators. Each has magnitude at most 1/h with h=1023 by F2914. Here h denotes a scalar bound, separate from the row root in I0425. Put the original gain signs into those inputs x,y. In the ideal numerator let the positive coefficient product be P=N/D. This includes the common unit multiplier squared. Use nonnegative integers p,q at most C. The true clipped or rounded paths elsewhere still require separate analysis.

For any final round errors |a|,|b|≤1/2, F2915–F2916 give

    2 h² D |(p x+a)(q y+b) − P x y|
      ≤ 2 |D p q−N| + h D (p+q) + h² D/2.

We can put the smaller multiplier on either side for this bound. Rounding a negative product at a tie need only satisfy the absolute error assumption. Minimize L(p,q)=2|D p q−N|+H(p+q), H=hD. This is a triangle bound based on the per-coordinate normalized amplitude. It omits correlations, the small change in root normalization and other layers. Its optimum need not maximize task performance or even minimize the actual worst-case error.

## A constant number of comparisons

Assume D>0, 0<N≤D C² and C≤260000. Zero target allows the zero pair. Put m=ceil(2√(N/D)). Then 1≤m≤2C. Use integer square roots or test D(m−1)²<4N≤Dm². Consider nonnegative ordered pairs.

1. Include (0,0). At sum m−1 include u=floor((m−1)/2), v=m−1−u. The product satisfies Duv≤N. For any sum k≤m−1, its product lies below the chord between zero and uv. Indeed 4xy≤k² and 4uv≥(m−1)²−1, with the equality-of-sums case handled by the balanced product. F2917–F2918 imply that one of the two endpoints has no larger loss.
2. At sum m, use q=m−p. Over max(0,m−C)≤p≤floor(m/2) the product increases. Bracket the crossing Dp(m−p)=N or clamp it at an endpoint. Compare the two nearest products. The exact candidate conditions from F2919–F2920 are

       q=C     or 2(Dpq−N)≤D(q−p+1)
       q≤p+1   or 2(N−Dpq)≤D(q−p−1).

3. One extra unit of sum costs H. If 2|Dpq−N|≤H then every larger sum loses. If q=C and Dpq≥N, the minimum feasible product at every larger sum is at least pq. F2921–F2923 prove the comparison and that one of these tests holds automatically for this range of C. To see the scale of the cutoff, the crossing conditions and m≤520000 imply q−p≤1022. Adjacent products in this slice differ by at most 1023 at the chosen pair.

Return the least loss over the three surviving pairs. These statements concern the stated loss over the full box. Feasibility of the candidates and the assignment of these rational targets to a particular checkpoint must still be checked. A shared rotary pair cannot normally rescale its two coordinates independently. For the other 64 coordinates retain a common pair scale or use the [phase moment objective](I0418-phase-gram.md).

## Relation to the proof

Use a shared cap C on absolute unrotated coefficients and on the norm of the gain-phase operator for every rotated pair. The [energy bound](I0425-head-budget.md) takes 4295 C²≤4294·16·(256 R)², followed by 2(R+8)²<B for the direct alphabet B. Choose the units at registration, using the [different exponent columns](I0426-unit-columns.md) when helpful. For Qwen4 this covers the normal scores after key selection. It supplies no certificate for the separate indexer. Real intermediate quality and the cost of the full hybrid proof remain open.

See [Lean](../Akita/PlainGains.lean) and [axiom inspection](../../bench/akita-opening-chain/results/plain-gains/axioms.log).
