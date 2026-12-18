---
id: O0392
from: [I0737, O0389, O0391, F5520, F5521, F5522, F5523, F5524, F5525, F5526, E05282]
keywords: [causal attention, mass, row error, pivot, normalization, diagonal fill, Qwen3-4B-Instruct-2507]
---

# Finer mass matters more than the placement of leftover units on these rows

The dual process of [O0391](O0391-byte-project.md) saves the last query of all 36 layers and 32 heads per request after timing. [Replay](../../bench/akita-opening-chain/research/qwen3-4b/row_distance.py) subtracts the smallest gap, recovers the original shift at mass 4096 and compares the two exact discrete rules against real normalized exponentials of the same integer logits. The temperature is 64 √128 (26/16)². Each entry is the mean row total variation in the [summary](../../bench/akita-opening-chain/results/qwen3-4b/run102/row-summary.csv).

| Input | Copies | Mass | Diagonal | Ordered pivot |
|---|---:|---:|---:|---:|
| History | 1 | 4096 | 0.020231 | 0.020220 |
| Space | 1 | 4096 | 0.017547 | 0.017535 |
| History | 1 | 32768 | 0.003571 | 0.003545 |
| Space | 1 | 32768 | 0.003234 | 0.003210 |

At mass 4096 on history, 168 rows improve and 123 regress under the pivot. Both current and predecessor labels are zero at 77.06% and 79.49% of sites in history and space. Even the predecessor can therefore be sparse. A proof would still need to authenticate omissions.

Repeating each row eight times gives diagonal errors of 0.076646 and 0.067144 at 4096 units and 0.020241 and 0.017555 at 32768. These synthetic repeats isolate the effect of distributing a finite mass. They hold scores fixed and do not exercise longer rotary positions, propagation through the layers or response quality. Test a continuous forward pass next.
