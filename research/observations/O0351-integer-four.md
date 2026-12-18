---
id: O0351
from: [I0001, I0644, I0645, I0646, I0647, I0648, F4434, F4437, F4442, F4443, F4446, F4447, O0263, O0337, O0349, O0350, E04637, E04638, E04640]
keywords: [Qwen3-4B-Instruct-2507, full integer decoder, mass crossing, attention, Q40, wide low, direction, full vocabulary, teacher forcing]
---

# Integer attention and a single Q40 pair through all 36 blocks

## Quality at the same 8,184 targets

Run the [g26 rule](../intents/I0648-integer-four.md) on the eight fixed 1,024-token histories of [O0350](O0350-ffn-transfer.md). The complete language decoder uses integer operations with registered rounded constants. Where GEMM is used for an integer sum, bound its absolute partial sums below 2⁵³ or split into smaller products. Recheck chosen coordinates and attention rows with separate direct integer calculations. The reference and vocabulary statistics use floating point. See [commands](../../bench/akita-opening-chain/research/qwen4b/README.md), [attention](../../bench/akita-opening-chain/research/qwen4b/attention.cpp), [replay](../../bench/akita-opening-chain/research/qwen4b/integer.py) and [full scoring](../../bench/akita-opening-chain/research/qwen4b/score.py).

The [full-vocabulary scores](../../bench/akita-opening-chain/results/qwen4b/fullquality4.csv) give mean KL 0.00283124 nats, 99th percentile 0.03104 and peak 0.44690 from the checkpoint. Of 153 winner changes, three have reference logit margin at least 0.5. Changes split into 132 of 6,138 on WikiText and 21 of 2,046 on math. Target hits change from 4,893 to 4,894 with 30 gains and 29 losses. Perplexity changes from 7.04280 to 7.02224. These are descriptive, paired results on reused histories. See [window resampling](../../bench/akita-opening-chain/results/qwen4b/fullpaired4.csv).

Join [positions](../../bench/akita-opening-chain/results/qwen4b/fullpositions4.csv.xz) to the [FFN ablation](../../bench/akita-opening-chain/results/qwen4b/positions4.csv.xz) by history and position. With floating attention, the single pair changed 123 winners. Replacing that attention changes 85 winners, including 56 new disagreements, 26 reversions and three different alternatives at previously changed positions. The two integer paths agree on 94 changed winners. No task-level gain, generation parity or certificate for the supplied targets follows.

## Representations

The [layer trace](../../bench/akita-opening-chain/results/qwen4b/fulllayers4.csv) includes 4,836,556,800 causal pairs. The maximum gap after shifting is 95,077 and the maximum residual mass is 11. There are no observed exceptions to the 131,072-entry address space. Q, K and V exceed the signed word interval 978,666, 29,977 and 6,780 times. Absolute maxima before rotation are 133,019, 88,003 and 78,685. Their [registration bounds](../../bench/akita-opening-chain/results/qwen4b/fullbounds4.csv) reach 810,534, 583,744 and 479,818. Peak state magnitude after a block is 8,218,137,785,082,998. Remaining [Gate support](../../bench/akita-opening-chain/results/qwen4b/fulladdresses4.csv) outside the old interval reaches 1,544,064 negative and 8,341 positive keys, with maxima from different histories.

Among 303,104 directions at k=1024 there are 17,845 signed exceptions, with peak magnitude 51,279. Each affected row has only one. The maximum span is 65,178. A constant offset per row works throughout and the sign mask never changes within a row. The 294,912 directions at k=256 fit outright. Two predecessor tests there need a freshly rounded direction. The [signed basis](../intents/I0646-shifted-row.md) includes a fallback for larger spans.

Compute 320 times the sum of max(k−w,0) over the [band histogram](../../bench/akita-opening-chain/results/qwen4b/fullnorm4.csv) divided by eight, with k now the band exponent. The raw bit-plane prices for the remaining upper digits are 16,744,880, 3,269,320, 66,720, 15,960 and 0 bytes per history at w=16,18,20,22,24. The [wide low](../Akita/WideLow.lean) at w=20 passes both range checks and reconstructs the exact biased remainder on every coordinate. It needs a wider marked dictionary, two low queries and an adjusted terminal. This comparison excludes those proof costs, band encoding and all other witnesses.

All caps, crossings and equality checks in this replay passed. These conditions leave open a proof binding every integer operation to a registered model, arbitrary-input range handling, the cost of the new tables and GPU timing.
