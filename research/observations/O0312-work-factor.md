---
id: O0312
from: [I0001, I0207, I0599, I0607, O0305, O0307, O0308, O0309, O0311, F4069, F4070, F4071, F4072, F4073, F4074, F4075, F4076, F4077, F4078, F4079, F4080, F4081, F4082, F4083, F4084, E04285, E04287, E04288, E04290, E04291, E04292]
keywords: [SNARK security bits, work factor, residual probability, verifier completion, classical random oracle, Akita, proof of work, Qwen3-0.6B]
---

# Work needed for a false proof and the probability at a fixed budget

## Decision

Prioritize the independent-vector single lane. It preserves the [measured H100 speed](O0309-paired-device.md) and has the smallest single-lane peak charge across every shape examined. Repeating the suffix remains useful when a deployment cares about a much smaller probability at a specific budget. No application format has an established end-to-end security level.

## Convention

In the [example discussed by Justin Thaler](https://a16zfrontier.com/posts/article/snark-security-and-performance), a linear s-bit SNARK benchmark has success probability about 2ᵏ⁻ˢ after 2ᵏ hash evaluations, for k ≤ s. We compare upper bounds to P(W) ≤ min(1, W / 2ˢ) for all positive work budgets. This is sufficient for a time-to-success ratio of at least 2ˢ in the stated work unit. A particular success probability such as 1/2 gives a different constant. The work unit below is a distinct charged classical logical attempt before one final verification, including unsuccessful grinding and alternative histories. To use actual time one must establish its relation to this accounting.

For work W = 2⁶⁴, [F4080](../Akita/WorkLevel.lean) gives the residual comparisons below.

| Linear work target | Maximum probability at 2⁶⁴ | Residual exponent |
|---|---:|---:|
| 100 | 2⁻³⁶ | 36 |
| 120 | 2⁻⁵⁶ | 56 |
| 128 | 2⁻⁶⁴ | 64 |
| 184 | 2⁻¹²⁰ | 120 |

The [previous experiment](O0307-query-budgets.md) tested probabilities at particular budgets. One point on a curve cannot establish a work factor. For a term proportional to W², doubling work quadruples the term. Adding 64 to its residual exponent at 2⁶⁴ gives a ratio at that point only. [F4084](../Akita/WorkLevel.lean) gives an endpoint test for comparing a nonnegative quadratic to a linear envelope over a whole interval.

## Comparing curves

Let q = (2⁶⁴ − 59)². In the first four rows the conditional bound is dW/q + 2⁻¹⁵³ with the indicated additional term. The fifth row isolates 100·choose(W,2)/q². The last two rows use the old illustration with n = W + 2²⁰, 20n²/q² and either 10n/q or 100·choose(n,2)/q². The 20 is hypothetical. The [computed table](../../bench/akita-opening-chain/results/qwen3-soundness/work/summary.csv) uses rational arithmetic before display. The two crossing columns give log₂ work where a bound first reaches the indicated probability. Neither is an estimate of how likely a successful attack actually is.

| Conditional formula | Residual at 2⁶⁴ | Crosses 1/2 | Crosses 1 | Whole bits meeting linear comparison for every W ≥ 1 |
|---|---:|---:|---:|---:|
| Original, 1,001 targets, d = 24 | 59.42 | 122.42 | 123.42 | 123 |
| Original, worst shape, d = 25 | 59.36 | 122.36 | 123.36 | 123 |
| Independent, d = 10 | 60.68 | 123.68 | 124.68 | 124 |
| Independent plus W/2¹²⁸ once | 60.54 | 123.54 | 124.54 | 124 |
| Two distinct hits only | 122.36 | 124.68 | 125.18 | 125 |
| Single, previous illustration | 60.68 | 123.55 | 124.45 | 104 |
| Pair, previous illustration | 121.87 | 124.44 | 124.94 | 124 |

The penultimate row shows the effect of the constant 2²⁰ completion reserve at W = 1. Its 104 is a limitation of that accounting. The [raw H100 comparison](../../bench/akita-opening-chain/results/qwen3-soundness/paired/summary.csv) measured 1,528.85 predictions/s for the original, 1,529.69 for independent and 846.83 for the pair. These are prepared proofs of a full supplied history. The matching request has 24 prompt tokens and 1,001 predictions.

## Paying for the final verifier

[Akita's own accounting](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/specs/transcript-grinding.md#fold-work-decision-and-total-security-accounting) includes previously untouched addresses completed by the verifier. Dropping this term to obtain a global work comparison would be unjustified. Use the following additional premises.

1. The strict statement and setup are fixed. The [application accounting](O0305-reader-schedule.md) holds for the committed candidates with fresh ideal challenges and [online grouping](O0307-query-budgets.md). Every ordinary charged slot has a full debit at most d/q. The original uses d ≤ 25, the independent profile d = 10.
2. At each selected native slot with at least two work bits the complete charge is at most r/q. Take r = 1 for the main illustration. The [local catalog](../../bench/akita-opening-chain/results/qwen3-soundness/native.csv) alone cannot supply the required full-tree premise. Distinct counted slots require distinct attempts. A fresh work prefix passes with conditional probability at most 1/4, including when the next slot is adaptively selected. No conditioning on eventual acceptance is allowed.
3. Discharge the remaining case by the actual verifier completion on original histories. At each verifier cut the bounds apply conditional on the preceding history, including the number of attempts already made. A separate event pays for any failures of these premises.

The [112 rows](../../bench/akita-opening-chain/results/qwen3-soundness/work/shapes.csv) cover 56 dimension and score-height pairs per projection choice. Every legal shape requires at least 1,100 native passes with two or more work bits. Let T count attempts of this kind paid before the one final verification.

- If T < 2,048, the first 2,048 attempts, padding missing ones by failures, give 1,024 or more passes with probability at most (5/4)²⁰⁴⁸ / 2¹⁰²⁴. Otherwise acceptance requires at least 77 more fresh passes, of probability at most 4⁻⁷⁷. [F4069–F4073](../Akita/WorkPasses.lean) bound the short accepted subevent by 2⁻¹⁵³. Each trial's conditional bound is enough.
- On the remaining paths, accumulate the unused (d−r)/q per selected trial. A static completion debit of (16,593 + 1,217r)/q covers even the application union and every native site at that rate. At r = 1, d = 10 the available numerator is at least 18,432 against 17,810. [F4074–F4079](../Akita/WorkCurve.lean) account for all preceding trials unconditionally and for completion on the long histories alone. The smaller bound (16,593 + 2r)/q also applies if the native charge is supported only on fresh sites reached before the first failure, with conditional pass probability at most 1/2 each.
- Thus the covered event costs at most dW/q + 2⁻¹⁵³. [F4082](../Akita/WorkLevel.lean) composes both cases and a separate common term. It requires the actual coverage hypotheses and history-dependent rates. The subevent budget for short paths has no division by their frequency.

## Remaining budget and limitations

At 120 bits, [F4083](../Akita/WorkLevel.lean) allows a total of 255 whole units of W/q including the short-path correction. With d = 10, up to 245 additional units fit if independently justified. The [budget table](../../bench/akita-opening-chain/results/qwen3-soundness/work/levels.csv) also evaluates an alternative allocation giving the whole reserve to a larger native charge. Taking d = 255, the sufficient static test admits r ≤ 154, or r ≤ 246 under the stronger reached-only premise. These allocations spend the same reserve. Negative room indicates a deficit.

This comparison does not supply a concrete security reduction. The [integer semantics](O0306-integer-envelope.md), actual coverage of all false claims, hash realization and oracle support, extraction time and error, and [binding at the reduction cost](O0308-lattice-assessment.md) remain separate obligations. A scalarized 169-bit quantum Core-SVP cost estimate gives no numerical allowance for them. Multiple final verifications need their own accounting. All oracle claims here concern classical access.
