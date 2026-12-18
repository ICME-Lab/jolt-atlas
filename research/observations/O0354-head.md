---
id: O0354
from: [I0001, I0648, I0650, F4448, F4451, F4452, F4453, F4454, F4457, F4467, F4468, F4469, O0337, O0351, O0353, E04652, E04661, E04665]
keywords: [Qwen3-4B-Instruct-2507, QKV, common head scale, signed word, tied decoder, Q40, teacher forcing, paired quality]
---

# One scale per head keeps all QKV outputs short on the integer path

Use the [same eight fixed histories](O0351-integer-four.md), BF16 checkpoint promoted to floating point, Q40 residual, single FFN pair, rotary gains, mass table, Q12 tied embedding and full-vocabulary score rule. Replace only the QKV registrations and their restoration. In [row and head](../intents/I0650-word-output.md) the physical value is the dot product rounded once with denominator 65536. Restore its factor before use. The [static conditions](O0353-word-output.md) cover every admissible input. Reproduce every layer registration against its own hash. Include all 4,836,556,800 causal pairs per arm and score all 8,184 supplied targets.

| Rule | Mean KL in nats | Perplexity | Different winner | At margin ≥0.5 | Target hits |
|---|---:|---:|---:|---:|---:|
| Checkpoint | 0 | 7.04280 | 0 | 0 | 4,893 |
| [g26](../../bench/akita-opening-chain/results/qwen4b/fullquality4.csv) | 0.00283124 | 7.02224 | 153 | 3 | 4,894 |
| [row](../../bench/akita-opening-chain/results/qwen4b/rowquality4.csv) | 0.00290328 | 7.02392 | 149 | 4 | 4,889 |
| [head](../../bench/akita-opening-chain/results/qwen4b/headquality4.csv) | 0.00281633 | 7.02342 | 147 | 2 | 4,897 |

Of the 147 changes in head, 124 are in the six WikiText windows and 23 in the two math windows. There are 26 gains and 22 losses against checkpoint target hits. The 99th percentile KL is 0.03024 and the maximum is 0.45059. The [paired join](../../bench/akita-opening-chain/results/qwen4b/paired-paths.csv) verifies identical positions, targets, reference margins, winners and losses. Compared with g26, head changes 72 choices. At 115 locations where both differ from the checkpoint, 113 pick the same alternative. Resampling eight whole windows 20,000 times with replacement gives a descriptive central 95% interval for head minus g26 of [−0.0000710, +0.0000446] nats in KL. For head minus row this is [−0.0001836, −0.0000092]. All three pairwise intervals on target hit rate include zero. These small reused panels do not settle quality.

The [head trace](../../bench/akita-opening-chain/results/qwen4b/headlayers4.csv) has physical absolute maxima 9,178, 23,619 and 23,043 for Q, K and V, maximum shifted gap 94,750 and no overflow. The [row trace](../../bench/akita-opening-chain/results/qwen4b/rowlayers4.csv) gives 14,423, 23,572, 22,988 and 94,513. In the [per-row registration](../../bench/akita-opening-chain/results/qwen4b/wordheads4.csv), 1,145 of 1,728 heads need more than one scale within the head. Instead [head](../../bench/akita-opening-chain/results/qwen4b/headbounds4.csv) allows a single square multiplier on each energy and a single V multiplier after mixing. It requires 648 bytes for all 1,728 exponents at three bits each before alignment. These are static model data. Carry this simpler registration alongside g26 for the next comparison. See [reproduction](../../bench/akita-opening-chain/research/qwen4b/README.md). No free response, proof bytes or device timing is inferred here.
