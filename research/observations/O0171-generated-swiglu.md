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
