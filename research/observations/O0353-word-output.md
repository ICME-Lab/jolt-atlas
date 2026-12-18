---
id: O0353
from: [I0562, I0583, I0617, I0646, I0650, F3785, F4448, F4449, F4450, F4451, F4452, F4453, F4454, F4455, F4456, F4457, F4467, F4468, F4469, O0323, O0325, O0351, E04643, E04644, E04646, E04647, E04648, E04649, E04651]
keywords: [Qwen3-4B-Instruct-2507, QKV, packed columns, registered scale, signed accumulator, head energy, Gram matrix, rotary grid, high digit]
---

# Two correction planes cover the eight 4B histories and a static Gram test covers all heads

## Exact control

Repeat the [Q40 trajectory](O0351-integer-four.md) and require byte-identical state digests and matching layer fields on all 288 pairs of history and depth. Over 8×1,024 positions the raw Q, K and V projections leave a signed word 1,015,423 times. A channel is one fixed output coordinate at one projection and layer. In the [occupied columns](../../bench/akita-opening-chain/results/qwen4b/wordcounts4.csv.xz), each row summarizes 1,024 source positions. Omit columns with zero corrections. A blank center indicates span above 65,535.

Price the [old list rule](O0325-selected-channels.md) with 216 projection planes, four bytes per plane, two per selected channel, five per remaining sparse entry and complete frequency bands. The selector can use different channels in different histories. The amounts below omit the commitment, auxiliary ranges and all other prover and verifier work.

| Scheme | Active channels per history | Slots | Remaining edits | List bytes per history |
|---|---:|---:|---:|---:|
| Raw | 1,149–1,477 | 0 | 82,022–151,013 | 410,974–755,929 |
| Raw | 1,149–1,477 | 1,024 | 181–684 | 3,753–6,224 |
| Raw | 1,149–1,477 | 2,048 | 0 | 3,162–3,818 |
| Predicted | 422–506 | 0 | 7,007–12,441 | 35,899–63,069 |
| Predicted | 422–506 | 1,024 | 0 | 1,708–1,876 |

The [full sweep](../../bench/akita-opening-chain/results/qwen4b/wordcolumns4.csv) includes a split-tie lower price in edits. The raw union has 2,164 channels, with 855 shared by all histories. The union after prediction has 854, with 187 shared by all. Centering fails in 2,106 of 10,591 raw channel-history pairs, or 116 of 3,714 after prediction. The [predictor](../../bench/akita-opening-chain/results/qwen4b/wordbounds4.csv) uses K=⌊(W+32768)/65536⌋ with 225,913 nonzeros. It leaves 72,211 out-of-word residuals. This exact change needs a read of KH in addition to the short product, even though [the remainder is unchanged](../Akita/WordOutput.lean).

## Two alternative registrations

The [per-output and common-head rules](../intents/I0650-word-output.md) allow a different integer function. Both pass the word condition on all 221,184 QKV weight rows, with maximum scale factor 32. At k=1024 every projection partial sum and its rounding bias therefore fit signed 32 bits, including a physical low-word input with up to two centered corrections. The short product reads need no input power and their outputs need no high words. The restored logical outputs still have large magnitudes. See the [plan](../../bench/akita-opening-chain/results/qwen4b/wordplan4.csv). Of 1,728 projection heads, 1,145 mix powers in the row version. The exp_bits field prices a per-output code even for the head variant, where one shared code per head suffices.

Use logical values in the existing energy and moment sums and distribute the challenged reads back to the physical outputs before the final trace opening. Multiplying already folded scales and words need not give the right answer. The new diagonal has a registration and contraction cost.

## Coverage at every admissible direction

For each of the three families, the [sum of individual squared caps](../../bench/akita-opening-chain/results/qwen4b/wordheads4.csv) covers 1,410 of the 1,440 Q and K heads at the old floor-root maximum 16,776,960. The largest passing bound across arms is 16,750,072. In layers 33 and 34 the remaining 30 bounds can reach 19,275,757.

Apply the [scaled Gram rule](../Akita/ScaledGram.lean) to just these 30 heads per family. Write c for the per-output factors and A for the integer matrix obtained by multiplying each registered row by its factor. Take L=51,837, C=⌈‖AAᵀ‖_F⌉ with the Frobenius norm, a=⌈√(L²C)/65536⌉ and b=⌈‖c‖₂/2⌉. Then the restored head energy is at most (a+b)². The [Gram certificates](../../bench/akita-opening-chain/results/qwen4b/wordgram4.csv) bring the largest remaining floor-root bound to 9,076,818 for g26, 9,077,237 for row and 9,077,836 for head. All fit. This is a sufficient test on the pinned weights under the certified direction input. It covers the QK directory independently of the eight histories and says nothing about arbitrary Gate or causal gap support.

See the [commands](../../bench/akita-opening-chain/research/qwen4b/README.md). These results give no matched GPU speed ranking and do not measure a complete 4B proof.
