---
id: O0213
from: [I0001, I0406, I0425, I0426, I0432, I0433, I0434, I0435, O0161, O0163, O0165, O0210, E03049, E03050, E03098, E03141, E03322, E03377, E03456, E03510, E03560]
keywords: [Qwen3-0.6B, GSM8K, paired generation, common mass, accuracy tolerance, noninferiority, simultaneous lower bound, calibration, attention address]
---

# Full common mass clears a three-point quality screen on held-out problems

After the [256-question pilot](O0161-unit-reasoning.md), reserve the 1063 remaining GSM8K main test questions, in SHA-256 ranks 256 through 1318. Use the same Qwen3-0.6B revision, non-thinking prompt, temperature 0.7, top 20 then mass 0.8, shared forward noise with seed 2979, and at most 512 generated tokens. A success needs a stop and a matching number in the last simple box. The [frozen comparison](../../bench/akita-opening-chain/research/quality-confirm/README.md) also requires every active gap address to fit 17 bits for direct methods, including the shift in the common-mass methods. The BF16 reference and compact Q10 have no such address test. Keep all failures.

## Differences from the common BF16 stream

BF16 stopped 1033 times and passed 653 problems. Wins and losses are discordant problems under the primary rule. Differences, intervals and lower limits are in percentage points. The last column lists which of the illustrative 1, 3 and 5 point margins the simultaneous lower limit supports.

| Procedure | Stops | Raw correct | Eligible | Wins / losses | Change and paired 95% interval | Joint lower | Margins |
|---|---:|---:|---:|---:|---|---:|---|
| Compact Q10 | 1029 | 649 | 649 | 108 / 112 | −0.376 [−3.104, +2.352] | −4.6533 | 5 |
| g26 | 1023 | 637 | 637 | 75 / 91 | −1.505 [−3.857, +0.847] | −5.6518 | — |
| g26 with sink128 | 1003 | 605 | 605 | 70 / 118 | −4.516 [−7.056, −1.976] | −9.3790 | — |
| r20 | 1034 | 660 | 660 | 84 / 77 | +0.659 [−1.693, +3.010] | −2.9304 | 3, 5 |
| r20 with sink128 | 991 | 599 | 599 | 71 / 125 | −5.080 [−7.620, −2.540] | −10.0784 | — |
| Group17p10 | 1037 | 651 | 488 | 52 / 217 | −15.522 [−18.438, −12.700] | −21.9099 | — |

The [full r20 rule](O0165-common-quality.md) holds probability mass at 2²⁰, uses the first passing center with K=1, places the residual on the anchor and rounds once after the output projection. Its largest shifted address was 116861. Both [short masks](O0163-sink-quality.md) lose correct answers even before statistical adjustment. Group17p10 has 316 out-of-contract histories with a maximum gap of 165871, including 163 raw successes. Ignoring address failures gives 79 wins and 81 losses, −0.188 [−2.540, +2.164] pp. A [subsequent representation](O0210-plateau-repair.md) can change address eligibility without changing a numerical operation. The original contrast keeps its frozen penalty.

## Reading the screen

See the [individual records](../../bench/akita-opening-chain/results/quality-confirm/items.csv), [summaries](../../bench/akita-opening-chain/results/quality-confirm/summary.csv) and [four paired judges](../../bench/akita-opening-chain/results/quality-confirm/quality.csv). On the fixed panel alone, r20 and Q10 meet a one-point margin. The three-point set adds g26. The five-point set also adds g26 with sink128. For the unadjusted paired intervals the one-point set is empty, r20 clears three, and Q10 and g26 join at five. The intervals use the exact percentiles of resampling whole problems with replacement.

Under an iid problem-pair model let d be the discordance probability and u the win probability conditional on discordance. The change is d(2u−1). Following [E03050](../events.md), upper-bound d with tail 1/6000 and lower-bound u given the discordance count with tail 49/6000. Multiply the first limit by the minimum of zero and twice the second limit less one. The union bound over the six contrasts gives at least 95% simultaneous lower coverage. This is a sensitivity analysis. It selects no acceptable margin, gives no ordering between the two leading candidates and does not address engine, seed, contamination, other tasks or larger models.

A valid address alone cannot certify the full inference. These generations measure quality. For [proof efficiency](../intents/I0432-quality-time.md) keep the entire supplied prompt and response fixed across procedures. No generation length or per-success count here earns a reduction in proof cost.
