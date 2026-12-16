---
id: O0236
from: [I0151, I0521, I0522, I0523, I0524, I0525, F3530, F3531, F3532, F3533, F3534, F3535, F3536, F3537, O0234, E03692, E03693, E03694, E03695, E03696, E03697, E03698]
keywords: [score interval, public selector, sparse middle, Qwen3-0.6B, discrete normalization, fixed replay, virtual ranges]
---

# Most rows allowed three score intervals but only 13 needed the middle

Apply [the new window](../intents/I0525-score-window.md) to the ten archived Q10 histories in [O0234](O0234-discrete-radius.md). Use p=20, h=8 or 10, either carrying the exact numerator or replacing it by dH before each addition. The update tensors stay frozen. A C++ replay reproduced all 40 SHA-256 digests over H and the original twelve fields. On every row check the slacks, guard conditions, encoding and interval counts with Python integers. Recompute every nonzero improvement from the witness.

Each line covers 482334 rows. Compare two independent score ranges each with width ceil(log₂ B), where B is the public upper bound on e+g+1, with one selected range of width floor(log₂ A) at the public lower bound A. Charge one leaf per started 16-bit word, with one implicit low word per range. Early bits exclude those lows.

| h | Carry | Correction rows | Allowed three | Used middle | Two ranges, leaves | Selected, leaves | Two ranges, early bits | Selected, early bits |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | Prefix | 7 | 482324 | 10 | 3189048 | 1483454 | 30253630 | 14162157 |
| 8 | Decoded | 4 | 482313 | 3 | 3189052 | 1483452 | 30253650 | 14162178 |
| 10 | Prefix | 8 | 482285 | 0 | 3498086 | 1594525 | 32182908 | 15126835 |
| 10 | Decoded | 3 | 482276 | 0 | 3498086 | 1594529 | 32182916 | 15126848 |

No row needed fallback. Both variants also pay two energy leaves and h−4 early energy bits per row. At h=10 on the exact prefix the new score width ranges from 40 to 55 bits. The explicit selector budget is 964619 bits here. A one-bit vector plus a sparse exception directory may suffice at lower cost. It still needs unambiguous parsing, binding and the middle option when required. See [individual histories](../../bench/akita-opening-chain/results/prefix-history/frozen.csv) and [replay instructions](../../bench/akita-opening-chain/research/prefix-history/README.md).

These counts concern only score slacks and the common energy window. The per-coordinate normalization residuals, authenticated projections, digit packing, padding, proof bytes, time and inference quality of a recomputed network are separate.
