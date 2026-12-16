---
id: O0218
from: [I0327, I0426, I0432, I0498, I0499, F2309, F2903, F3376, F3377, F3378, F3379, F3380, F3381, O0210, O0213, E03536, E03538, E03560, E03583]
keywords: [GSM8K, Group17p10, displacement, plateau, sparse address, bit width, interval cover, score gap]
---

# Only 43 positions on the common panel need a 17-bit correction

Use all 64 [fixed prompt and response pairs](../../bench/akita-opening-chain/results/answer-proof/fixed.csv) with 22956 input positions and 17375 targets. Separately take all 1063 Group17p10 generations in the [held-out comparison](O0213-quality-confirm.md). The [replay](../../bench/akita-opening-chain/research/repair-history/README.md) checked the token hashes and the six attention tables, recomputed every fixed pair and reproduced each peak for the 316 generations exceeding the direct address. The other 747 cached peaks establish empty sets at width 131072.

For the [same exact labels](O0210-plateau-repair.md), count every live gap ≥B as forced and allow optional displacements inside a run as in [I0499](../intents/I0499-repair-history.md). One displacement of size L sufficed in every tested case. Each forced gap after displacement was in range with label zero. All lengths in bytes include a tag for every history. The minimum selects per history among direct positions, subset rank, query runs or key runs.

| Histories | B | L | Affected | Forced | Max per history | Direct | Rank | Query runs | Key runs | Minimum | Max minimum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed | 131072 | 34800 | 20 | 43 | 7 | 235 | 230 | 274 | 225 | 206 | 20 |
| Fixed | 131072 | 75046 | 20 | 43 | 7 | 235 | 230 | 283 | 243 | 220 | 24 |
| Fixed | 110949 | 54923 | 59 | 1717 | 186 | 5700 | 4676 | 6624 | 6562 | 4651 | 475 |
| Generated | 131072 | 34800 | 316 | 763 | 39 | 4002 | 3880 | 4429 | 4072 | 3566 | 104 |
| Generated | 131072 | 75046 | 316 | 763 | 39 | 4002 | 3880 | 4663 | 4266 | 3724 | 111 |

The [fixed denominator](../../bench/akita-opening-chain/results/repair-history/summary.csv) is 2003281728 live scores. The generated panel has 30512253632. At the larger width the [histories](../../bench/akita-opening-chain/results/repair-history/histories.csv) include 24 affected key columns on fixed inputs, yet even the smaller L needs 30 key runs. The peak per head and the number of free sites between overflows affect encoding. The [head counts](../../bench/akita-opening-chain/results/repair-history/heads.csv) give the forced set sizes by layer, head and unit.

These are post hoc representation lengths. They leave eligibility in the frozen comparison unchanged, give no envelope on unseen histories and do not measure decoding, verification, disclosure or proof speed. A public direct list costs only 29 extra bytes across the fixed panel relative to the per-history minimum at B=131072. The narrower width still requires 17 bits for a plain address.
