---
id: O0250
from: [I0001, I0111, I0171, I0432, I0455, I0456, I0532, I0535, F3592, F3593, F3594, F3595, F3596, F3597, O0245, E03785, E03790, E03791, E03794, E03796, E03808]
keywords: [Akita, Qwen3-0.6B, model opening, signed digits, split groups, quadratic restriction, performance, proof bytes, public corrections]
---

# A split Akita opening was faster than the smaller square schedule

Use the [E=30 registration](O0245-level-model.md) over all 264241152 Up, Down, V and O entries. Use base exponents 10 for Up and Down and 8 for V and O, with two radix-eight refinements each. Generate 63 panels of 2²² entries from the original checkpoint. Check all 112 matrix digests and compute direct projections of the signed high and two low digits. At the same external matrix point and mixture of panels, ask for the aggregate evaluated at digit coordinate z. The three full representations have the same aggregate at every tested z.

* Three uses 189 columns at 22 variables under a ten-bit bound.
* Square uses 63 columns at 24 variables under a five-bit bound and the [quadratic line restriction](../intents/I0535-level-model.md). Transmit two scalars in addition to the 63 evaluations.
* Split uses a separate low group of 63 columns at 23 variables and a base group of 63 at 22. On the low axis evaluate at z/(1+z). At z=−1 bind the aggregate first low value u and check the low opening at fresh t against u+t(target−base), with public corrections removed from target.
* Plain uses 63 signed 16-bit columns. Dividing the fine projection by 64 answers just z=1/8.

## General digit coordinate

Use three predetermined extension arguments, each with four independent processes per layout in rotating orders. Four Rayon workers on the local M3 Pro. Warm sums the measured projection scan, reduction and Akita prove stages. Registration includes source import and commitment. The process also prepares and reads the inputs. Times are in seconds except for verification. Report sample standard deviation over the 12 warm measurements and the largest whole-process RSS in decimal GB. It includes source preparation, registration and the separate fine trial. Proof bytes are the mean of actual reduction and PCS lengths, rounded to one decimal place.

| Layout | Register | Project | Open | Warm | SD | Verify ms | Peak GB | Reduction bytes | Proof bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Three | 2.1354 | 0.0618 | 1.2539 | 1.3161 | 0.0233 | 6.67 | 2.207 | 3024 | 77902.0 |
| Square | 0.8042 | 0.0829 | 0.9680 | 1.0513 | 0.0051 | 5.83 | 2.143 | 1040 | 75900.7 |
| Split | 0.7943 | 0.0617 | 0.8463 | 0.9085 | 0.0058 | 6.51 | 2.163 | 2016 | 77060.7 |

Split saved 31.0% of mean warm time against Three and 13.6% against Square, while Square had the shortest proof and lowest verification time. The planner's summed output counts were 35572224, 30181120 and 41592704 respectively. They did not predict this ordering. The general layouts all use 179088 bytes of side records and respectively 256, 256 and 512 bytes of anchors. Include the 32-byte model digest and relevant public catalog and policy separately.

## Fine point and independent checks

At the same z=1/8 query, four warm measurements averaged 0.5517 s for Plain, 1.3442 s for Three, 1.0566 s for Square and 0.9263 s for Split. Plain used 178860 side bytes and a 256-byte anchor. Its proof had 76053 bytes and verification averaged 5.50 ms, with 1.632 GB peak RSS. This control does not replace the required general read.

The [audit](../../bench/akita-opening-chain/results/level-opening/checks.csv) also used −1, a root of z²+z+33, zero and 32 for the general layouts. All 32 openings verified, and 60 altered targets or messages were rejected. In a separate timing run all 64 openings verified. A reader in the same process recomputed public inputs and statements from the registered data. No process consumed a prior timing trial's proof. The projection runs before the source is moved into the PCS, so warm is an additive measurement and does not measure a deployed worker's retained state. The external point and target are supplied for a single aggregate. There is no reduction here from full inference to this query, test of hiding, or measurement of a complete request.

[Procedure](../../bench/akita-opening-chain/research/level-opening/README.md), [timed trials](../../bench/akita-opening-chain/results/level-opening/trials.csv), [summary](../../bench/akita-opening-chain/results/level-opening/summary.csv) and [independent targets](../../bench/akita-opening-chain/results/level-opening/answers).
