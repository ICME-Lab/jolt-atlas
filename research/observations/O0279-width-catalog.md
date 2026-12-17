---
id: O0279
from: [I0053, I0111, I0230, I0533, I0559, I0565, I0567, I0575, I0576, I0577, I0578, F3861, F3862, O0269, O0276, O0277, O0278, E04066, E04068, E04069, E04071, E04072]
keywords: [Qwen3-0.6B, Akita, signed bits, source digits, public correction, transposed weight, recursive witness, schedule, radix 128]
---

# The lone O exception matters to the schedule only under some groupings

Use the [same logical integers](O0276-deferred-updates.md) and disjoint 1024² tiles, in one to three groups at a common point. Hold the root opening basis at 3. The [planner and checker](../../bench/akita-opening-chain/research/width-catalog/README.md) exported and read all 88 catalogs with 158 group profiles. The automatic 12-bit vocabulary catalog reproduced the original artifact byte for byte. A uniform 13-bit contract lets all logical vocabulary, O and Down weights enter directly. To preserve the model with centered 12-bit sources, a public correction for the one exceptional O position costs six bytes in this format. The [fixed shift](../Akita/OneWeight.lean) can also remove this exception. There is no need to change this logical weight.

Selected [costs](../../bench/akita-opening-chain/results/width-catalog/summary.csv) count nonzero corrections, tile-size source digit planes, the sum of native root and recursive output witness lengths and the estimated number of setup field elements. Each source plane has 1048576 coefficients. Pinned means one digit at the declared high width. The other rows use automatic source basis choice.

| Widths by group | Corrections | Planes | Total length | Setup |
|---|---:|---:|---:|---:|
| Vocabulary 12 | 0 | 298 | 19746048 | 3356672 |
| Vocabulary 10 pinned | 0 | 149 | 17252864 | 4195840 |
| Vocabulary 9 | 1 | 298 | 17141760 | 3356672 |
| Vocabulary 8 | 11400 | 149 | 15754240 | 3356672 |
| Vocabulary, O and Down 13 | 0 | 746 | 33836800 | 8402944 |
| Vocabulary, O and Down 12 | 1 | 746 | 33836800 | 8402944 |
| Vocabulary, O and Down 10 | 19482 | 746 | 33836800 | 8402944 |
| 3, 8, 13 on the same 373 | 12160 | 373 | 36964992 | 5249024 |
| 3, 8, 12 on the same 373 | 12161 | 373 | 35685504 | 5249024 |
| All 625 at 13 | 128 | 1250 | 48186880 | 14080000 |
| All 625 at 12 | 416 | 1250 | 48186880 | 14080000 |
| All 625 at 8 | 14064861 | 1250 | 48186880 | 14080000 |

For the single group of 373 the [12 and 13 profiles](../../bench/akita-opening-chain/results/width-catalog/profiles.csv) both use two radix-128 digits, with range −8256 through 8127. Their estimated payload is 79344 bytes. With Down refinements separated at 3 bits and vocabulary plus Down bases at 8, only 56 O blocks remain. This third group's Fold changes from eight digits at 13 to seven at 12. An exact recentering is sufficient for the shorter choice. Halving the source planes increased the summed length relative to the uniform 13 control.

The last three rows add 84 Gate, 84 Up base and 84 Up refinement tiles. At 13 bits the [128 corrections](../../bench/akita-opening-chain/results/width-catalog/counts.csv) are 112 in the folded Gate and 16 in Up base. Even at 16 bits, 7 and 3 respectively escape. A signed i16 cast of these logical operands would change the model. At 8 bits the much larger public list buys no reduction in the summed length of this automatic schedule.

Shape, disclosure and estimated payload are distinct. No device time was measured here. The vocabulary comparison has an [existing application](O0269-split-opening.md). The models with 373 and 625 tiles assume the upstream trace can supply all corresponding evaluations at a single point. They omit QKV, the earlier lookup and trace arguments and all other model linkage. There is no verification or timing claim for a complete inference proof.
