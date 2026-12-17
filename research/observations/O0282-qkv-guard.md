---
id: O0282
from: [I0001, I0432, I0443, I0523, I0559, I0578, I0582, I0583, F3018, F3901, F3902, F3903, O0169, O0276, O0279, O0281, E04101, E04102, E04103, E04104, E04105, E04106]
keywords: [Qwen3-0.6B, QKV guard, Gate, input scale, shifted column, cubic channel, short source, sparse high part, BF16, quantization error]
---

# The shifted physical codes avoid nearly three million signed 16-bit exceptions

Use all Q,K,V and Gate matrices in 28 layers of the [folded model](../intents/I0523-folded-prefix.md). Each layer has 2048, 1024, 1024 and 3072 rows respectively, with 1024 input columns. These are 196 square tiles with 205520896 integer entries. Q,K,V use folded weights scaled by 65536 and Gate uses 1024. Multiplying by H gives Q26 and Q18 respectively. The [original registered shifts and short values](../../bench/akita-opening-chain/results/qkv-guard/matrices.csv) reproduce the original logical integer matrices exactly.

## Identical arithmetic

| Matrix | Logical positions outside signed 16 | Shifted columns | Potential cubic lines on the 1024 channels |
|---|---:|---:|---:|
| Q | 1660199 | 12552 | 16696 |
| K | 558993 | 9069 | 7348 |
| V | 735296 | 8140 | 5470 |
| Gate | 7 | 1 | 30 |

These are registrations before any choice of schedule. A list of 2954495 point corrections at six bytes per entry takes 17726970 bytes. The input shifts at two bytes per affected column and a two-byte count per matrix need 59748 bytes. In the [cubic channel](../intents/I0583-qkv-guard.md), the third coefficient can be zero on any line whose two public scale vectors agree on the entire lower subcube. At most 29544 of 196×1023 lines can have a changing factor here. This does not charge for evaluating the rest of the messages. At signed 12, centering the same stored codes still requires 39513440 position corrections across these 196 tiles. The [lone signed 12-bit exception](O0278-one-weight.md) was for O alone, a different family with a different scale.

## Recomputing the arithmetic

For each column choose the smallest nonnegative binary shift that fits all its signed codes, starting again from the folded BF16 values. Restore the shift before accumulating the dot product. Compare against the original logical integers using the Frobenius norm of the difference divided by the reference norm.

| Signed bits | Changed entries across the four families | Q | K | V | Gate |
|---|---:|---:|---:|---:|---:|
| 12 | 90919813 | 0.001372 | 0.001058 | 0.000846 | 0.002217 |
| 10 | 112720540 | 0.005470 | 0.004218 | 0.003369 | 0.009381 |
| 8 | 162851559 | 0.021884 | 0.016868 | 0.013459 | 0.039751 |

The [complete sweep](../../bench/akita-opening-chain/results/qkv-guard/summary.csv) includes 8 through 16 bits and a cap at two extra shift bits with explicit exceptions. The [replay](../../bench/akita-opening-chain/research/qkv-guard/README.md) checks the exact controls and every declared code bound. The 112 QKV tiles added to the 625 in O0281 give 737 main tiles. These counts omit gains and other parameters such as the phase table. A low matrix error can coexist with changed decisions. The modified variants need new numerical bounds and direct quality measurements. There is no elapsed proof comparison here.
