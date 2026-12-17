---
id: I0607
from: [I0001, I0207, I0599, I0603, I0605, I0606, F4008, F4037, F4039, F4066, O0305, O0307, O0308, O0309, O0311, E04285, E04286, E04287]
keywords: [SNARK work factor, time-success ratio, verifier completion, adaptive work, security bits, conditional probability, proof of work]
---

# How much work is required for a false proof to succeed?

Use the [SNARK example in Justin Thaler's discussion](https://a16zfrontier.com/posts/article/snark-security-and-performance) to interpret the user's 100-bit minimum and 120-bit goal. Report the curve for a stated unit of work. Use P(W) ≤ min(1, W / 2ˢ) as a sufficient linear comparison for s bits. Also report the work at which a nonlinear upper bound reaches a constant. An upper bound reaching one makes the guarantee vacuous there. It gives no method to achieve that probability.

At W = 2⁶⁴ the linear comparison requires residual probability exponents 36 and 56. The previous [two-lane stress test](../observations/O0307-query-budgets.md) sought the stronger residual bounds 100 and 120 at that one point. For a quadratic contribution, adding 64 to one observed exponent cannot recover a global work factor. Price the complete curve, including linear and common terms. Keep hash requests, computational steps and the cost model of the scheduled lattice assumption separate.

## Can the last verifier be charged without a fixed overhead?

Consider one adversary, one final packet and its verification. Count even unsuccessful nonce attempts. The [pinned accounting](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/specs/transcript-grinding.md#fold-work-decision-and-total-security-accounting) includes untouched verifier addresses. A fixed completion allowance is safe in a bound at one large budget. It can dominate a comparison for all positive adversary budgets.

For a single lane, split at a threshold in the number of distinct addresses checked before the final packet for work gates with at least two bits. A valid packet needs many such passes. A short list of trials rarely gives that many. When the short list falls below the necessary count, the verifier must complete fresh successes on its own tape. A long list gives slack because these attempts have a lower rate than the largest application rate. Charge the actual sum of the verifier prices against this slack. Do not condition earlier trials on the length of the final list.

Establish the finite counting result. Check every supported shape, including very short histories and one-target calls. Identify the premises that remain for the concrete reader. Even if all algebraic work fits, a proof of the time and error terms at the actual reduction cost and an explicit binding assumption are needed.
