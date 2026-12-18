---
id: O0356
from: [I0641, I0642, I0643, I0653, F4475, F4476, F4477, F4478, F4479, F4480, F4481, F4482, F4483, O0348, O0351, O0354, E04656, E04659, E04660]
keywords: [Qwen3-4B-Instruct-2507, Qwen3-0.6B, exterior, Gate, aligned page, private support, zero plateau, shared high, multiplicity, histogram]
---

# Extending the dense zero plateau makes the remaining high words cheap

Use the 18 earlier [two-label 0.6B lists](O0348-exterior.md) and eight fixed 4B histories under each of [three registrations](O0354-head.md). Run the [layout search](../../bench/akita-opening-chain/research/qwen4b/pages.py) on distinct exterior keys. Check their recorded digests. Reserve 25 blocks of 262,144 slots including 131,072 gaps and the original Gate interval [−2224128, 4198400). Add j slices of D=16,384 negative keys each. Reserve D positive slots. The rest of the indicated blocks is the negative capacity.

For a remaining negative key x group by floor((−2224129−jD−x)/65536). Use a high word shared by s aligned consecutive positions, with one low per position. Complete pages with duplicates and unused pages with legal keys. Enumerate powers of two s dividing D. [F4475–F4481](../Akita/SharedHigh.lean) give the legal key intervals, the one-label positive construction, an occupancy bound and the remaining high read after folding the low axes. On 4B a positive key uses v=4100+l+65536h and x=1024v+e−512 with the two tests on e and 1023−e. The minimum 4197888 is already on the affine branch. The two-label control also has to enforce the coarse label.

| Model | Blocks | j | s | Negative capacity | Peak occupied after padding | Early words | Word queries |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.6B | 26 | 5 | 1 | 163,840 | 159,622 | 393,216 | 442,368 |
| 0.6B | 26 | 5 | 8 | 163,840 | 162,096 | 249,856 | 299,008 |
| 4B | 31 | 85 | 1 | 163,840 | 162,291 | 376,832 | 393,216 |
| 4B | 31 | 85 | 16 | 163,840 | 163,280 | 223,232 | 239,616 |
| 4B | 32 | 108 | 1 | 49,152 | 35,786 | 147,456 | 163,840 |
| 4B | 32 | 108 | 128 | 49,152 | 43,264 | 98,688 | 115,072 |

The 31-block baseline with j=0 and s=1 spends 3,162,112 early words on 4B. Most of the saving comes from the extension. [Fitting on g26 alone](../../bench/akita-opening-chain/results/qwen4b/page-plans.csv) yields the same minima as fitting on all 24 lists. In the shared 31-block case g26 peaks at 163,152 and the other two variants leave as few as 560 free slots. The [packed results](../../bench/akita-opening-chain/results/qwen4b/pages.csv) use fixed layouts per row of the table. The 24 lists share eight underlying token sequences. Keep a fallback for overflow.

At 1,024 tokens, Gate and causal scores take 3,674.25 blocks. The four slabs of sizes 2²⁹, 2²⁸, 2²⁷ and 2²⁵ cover 3,712 blocks. After rounding up the diagonal and reserving all 32 table blocks, five full blocks remain. Gate plus pairs plus the 32 probes total 971,571,200 positions, within 30 bits. [F4482 and F4483](../Akita/SharedHigh.lean) count only these terms. Do not transfer the old 29-bit budget. The 32nd block adds table cells and may increase device time. These are commitments and query counts under a proposed layout, without a hiding claim, a complete opening, or a GPU comparison.
