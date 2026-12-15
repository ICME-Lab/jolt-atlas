---
id: O0125
from: [I0329, I0331, I0332, I0333, F2336, F2338, F2342, F2343, F2344, F2345, F2346, O0001, O0117, E02561, E02562, E02563, E02564, E02565, E02566]
keywords: [Qwen3-0.6B, causal attention, exact zero, channel potentials, negative result, outward rounding, empirical distribution]
---

# Whole-head populations rarely certify the abundant zeros

The [arithmetic screen](../../bench/akita-opening-chain/research/axis-screen/README.md) used all 4,032 head cases on the original nine Q10 inputs. Of 1,656,937,408 causal cells, 1,480,840,697 had a zero exponential. The [exact comparisons](../../bench/akita-opening-chain/results/axis-screen/heads.csv) found no positive cell under any of the skip masks.

| Axis bound | Omitted pairs | One-bin grid | Sixteen-bin grid |
|---|---:|---:|---:|
| Sorted original | 708,397 | 668,364 | 298,525 |
| Sorted Walsh pairs | 534,480 | 503,186 | 206,544 |
| Lower total per rotary pair | 754,978 | 714,252 | 323,029 |
| Translated quadratic | 3,999 | 3,755 | 971 |
| Most exact omissions per head | 758,593 | 717,436 | 323,745 |

The last row covers 0.046% of all causal cells. Of its omissions 659,846 came from p1024 and 73,133 from pmax. On p54 all four counts are zero. See [the summaries](../../bench/akita-opening-chain/results/axis-screen/summary.csv) and [the independent count checks](../../bench/akita-opening-chain/results/axis-screen/audit.log). Reselecting independently for the favorable net byte estimate with six bytes per active endpoint gives just 583,702 bytes across the nine requests under the one-byte assumption, and 1,320,624 under the two-byte assumption. These figures omit the charges for proving and describing the functions and masks.

Do not implement this population rule in the prover. It optimizes the sum on the two complete lists. Its failure to remove many pairs leaves open the effect of a different choice of populations, a more selective objective or a different basis. The measurements impose no limit on all possible potentials or other integer procedures.
