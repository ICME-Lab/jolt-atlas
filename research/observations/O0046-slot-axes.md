---
id: O0046
from: [I0168, I0170, I0183, I0188, O0031, O0033]
keywords: [Qwen3-0.6B, sparse high words, time axis, channel partition, directory, slot occupancy, tensor permutation]
---

# Permuting axes often saved too few slots to change the commitment width

[The scan](../../bench/akita-opening-chain/research/causal/slot_axes.py) checked the hashes of all eight `selected` packets and their [original occupancies](../../bench/akita-opening-chain/results/channel-slots/occupancy.csv). Each choice permutes the low k bits of the channel with the high k bits of time. All neighboring residual inputs use a common k. The adaptive rule minimizes the number of occupied slots, breaking ties on neighboring overlaps and then on k. The two-choice rule tests only k = 0 and the largest legal k.

| Case | Channel slots | Two choices | Adaptive | Adaptive overlap | Extra layout bytes |
|---|---:|---:|---:|---:|---:|
| p54 | 7,139 | 7,061 | 7,053 | 1,669 | 288 |
| p54-jp | 5,622 | 5,477 | 4,819 | 1,340 | 254 |
| p216 | 8,407 | 8,313 | 8,302 | 1,980 | 306 |
| wiki00 | 17,617 | 17,364 | 17,362 | 5,145 | 322 |
| p1001 | 12,758 | 12,557 | 12,525 | 3,565 | 333 |
| wiki23 | 17,107 | 16,843 | 16,840 | 4,600 | 320 |
| p1024 | 8,492 | 8,389 | 8,329 | 2,013 | 313 |
| pmax | 12,758 | 12,557 | 12,525 | 3,565 | 333 |

[The detailed counts](../../bench/akita-opening-chain/results/slot-axes/tilings.csv) include the full transpose and the histogram of chosen k values. With 171 scale slots and 1,024 slots per polynomial, the widest long example still needs 18 polynomials. The chosen p54-jp layout moved 192 planes and increased a single-reader operation proxy from 41,270 to 49,451. That proxy counts one time and channel projection per nonempty plane and one multiplication per occupied slot. Only active row groups are charged. It excludes repeated terms, cross-plane reuse, the subsequent slot projection and proof generation.

All adaptive addresses were inverted, and direct and factored small-integer coefficients agreed for every occupied slot on one deterministic reader. This is an analysis of the saved high lists. No new Akita schedule was selected by this experiment.
