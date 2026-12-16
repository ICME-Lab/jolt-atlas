---
id: O0171
from: [I0406, I0432, I0443, O0161, O0170, E03131, E03153, E03167]
keywords: [Qwen3, generated answers, GSM8K, SwiGLU, paired uncertainty, task accuracy, fixed responses]
---

# Close predictions on supplied prefixes did not settle the task-quality question

The [prespecified v16 intervention](../events.md) changes the RMS gain placement and the row code, fixes the Gate table and defers two FFN roundings. Use the [same 256 development problems](O0161-unit-reasoning.md), with a common counter seed, non-thinking format, 512-token cap, 0.7 temperature, top 20 and top-p 0.8 on the retained mass. Rerun the full autoregressive trajectory from the given prompt, with separate caches. A strict hit requires a stop and a correct last simple boxed answer. Compare to both original BF16 and the g26 integer control. These task hashes differ from all [64 fixed trajectories](O0170-swiglu-quality.md).

| Strict comparison | Hits | Reference | Gains | Losses | Difference in percentage points | 95% paired bootstrap |
|---|---:|---:|---:|---:|---:|---:|
| v16 vs BF16 | 150 | 159 | 14 | 23 | −3.52 | [−8.20,+1.17] |
| v16 vs g26 | 150 | 158 | 16 | 24 | −3.12 | [−7.81,+1.56] |

The [paired table](../../bench/akita-opening-chain/results/swiglu-quality/tasks.csv) also gives 245 stops for v16 vs 246 BF16 and 152 vs 161 correct under a last-number diagnostic. The [individual outcomes](../../bench/akita-opening-chain/results/swiglu-quality/development.csv) preserve both decision and sequence hashes. The [script](../../bench/akita-opening-chain/research/swiglu-quality/pilot.py) uses the empirical paired distribution with integer polynomial coefficients for its quantiles.

The point estimate fits a five-point loss budget and exceeds a three-point budget against BF16. The interval settles neither, including the one-point comparison. Do not infer a task-quality threshold from the high-margin flip count or the conditional loss. This single development pilot cannot isolate why decisions changed, does not certify proof eligibility during free generation, and supplies no timing credit for different output lengths.

## Separating two changes

After observing the primary result we assigned two additional [development contrasts](../events.md) in E03168. The original g26 normalization and Gate table keep both roundings in g26 and defer them in defer. The spherical v16 input, gain folding and Gate table keep them in s16 and defer them in v16. In the rounded cases each Up dot and each resulting product is rounded to Q10. All four arms then apply Down with their matched final divisor. The two normalization families also differ in their weight and label codes. All scores below are exploratory, sharing the same tasks and sampler as above.

| Strict comparison | Hits | Reference | Gains | Losses | Difference in percentage points | 95% paired bootstrap |
|---|---:|---:|---:|---:|---:|---:|
| g26 vs BF16 | 158 | 159 | 16 | 17 | −0.39 | [−4.69,+3.91] |
| defer vs BF16 | 149 | 159 | 14 | 24 | −3.91 | [−8.59,+0.78] |
| s16 vs BF16 | 153 | 159 | 18 | 24 | −2.34 | [−7.42,+2.73] |
| defer vs g26 | 149 | 158 | 13 | 22 | −3.52 | [−8.20,+0.78] |
| v16 vs s16 | 150 | 153 | 20 | 23 | −1.17 | [−6.25,+3.91] |
| s16 vs g26 | 153 | 158 | 22 | 27 | −1.95 | [−7.42,+3.52] |
| v16 vs defer | 150 | 149 | 22 | 21 | +0.39 | [−4.69,+5.47] |

The [paired difference of changes](../../bench/akita-opening-chain/results/swiglu-quality/interaction.csv) (v16−s16)−(defer−g26) is +2.34 points [−4.69,+9.38]. Per-question differences of −2, −1, 0, 1, 2 occur 2, 26, 198, 24 and 6 times. For the bootstrap multiply the empirical five-term polynomial by itself to the 256th power, then divide the integer exponents after recentering by 256 to get the change in mean. These are exact quantiles for that resampling law. The intervals are pointwise and the questions form a development panel.

Both decisions to defer have negative point estimates with intervals including zero. The contrast between them also includes zero. Even v16 and defer, one strict hit apart, disagree on 43 strict outcomes. The defer and s16 arms have 248 and 249 stops and 150 and 153 last-number hits. No isolated effect supports treating the quality loss of a change as negligible. In particular, the small [conditional KL change](O0170-swiglu-quality.md) with defer did not predict which final answers would change.
