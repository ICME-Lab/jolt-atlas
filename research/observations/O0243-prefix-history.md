---
id: O0243
from: [I0001, I0406, I0432, I0435, I0443, I0513, I0521, I0522, I0523, I0525, I0529, O0170, O0234, O0235, O0236, E03687, E03741]
keywords: [Qwen3-0.6B, exact prefix, integer inference, BF16, fixed history, reference KL, causal attention, activation precision, residual width]
---

# Reducing the mass narrowed the prefix while preserving the observed next-token fit

Use the 64 preselected BF16 histories of [the earlier FFN test](O0170-swiglu-quality.md). Recompute every integer update from the current trajectory on all 22956 input positions, including prefill. Predict every supplied response token, 17375 in total. Use the full BF16 checkpoint on exactly the same inputs, with no autoregressive substitution. Every old r20 top-token digest reproduced the control. BF16 mean target negative log likelihood was 0.155036 and its top token matched 16517 supplied targets. Of all positions, 15352 had a BF16 log probability gap of at least one between the top two.

## One shared prefix

Use the [folded registration](../intents/I0523-folded-prefix.md), the selected [discrete divisor](../intents/I0521-discrete-radius.md) and its [score window](../intents/I0525-score-window.md). Use h=10 before attention and at the tied output. h in the table applies to the FFN. For p mass bits the scale per Q10 unit is 2^(12+p). Round V to Q10 and apply Q12 O. The original-style FFN on these directions rounds Gate to Q8, Up to Q10 and the activated product to Q10. Round and decoded are controls carrying the nearest Q10 skip or dH respectively. The other new procedures carry the exact prefix.

| Carry | p | h | Mean KL | Target loss | Changed top | Correct | Third digit rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| Old r20 | 20 | — | 0.001410 | 0.155977 | 176 | 16525 | — |
| Round | 20 | 10 | 0.001264 | 0.155608 | 176 | 16523 | 812433 |
| Decoded | 20 | 10 | 0.001261 | 0.155815 | 183 | 16524 | 812446 |
| Exact | 20 | 10 | 0.001246 | 0.155683 | 167 | 16527 | 812413 |
| Exact | 20 | 8 | 0.001231 | 0.155717 | 175 | 16523 | 1020978 |
| Exact | 18 | 10 | 0.001219 | 0.155609 | 171 | 16529 | 402544 |
| Exact | 16 | 10 | 0.001189 | 0.155596 | 165 | 16537 | 89900 |
| Exact | 14 | 10 | 0.001223 | 0.155685 | 175 | 16544 | 3264 |

KL uses BF16 as the first argument. Correct counts matches to the supplied token. At p=16,h=10, differences to old r20 were −0.000222 [−0.000309,−0.000147] in KL and −0.000382 [−0.000810,+0.000036] in target loss. Even here the absolute excess loss over BF16 was +0.000560 [+0.000085,+0.001019]. At p=14 the excess was +0.000650 [+0.000194,+0.001099]. Intervals are 2.5 and 97.5 percentiles from 30000 paired resamplings of complete histories with target counts intact. The reused panel and multiple comparisons make these descriptive. Compare the round and decoded rows to isolate the carry choice. The whole change from old r20 includes different weights and normalization.

## Virtual expanded width

Here h=8 and p=v+f−10. Round the raw Gate at exponent g to f before the activation. Keep the raw Up exponent v, multiply without a second division and use the same Q12 Down. The label is zero or identity in the two tails without clipping the positive output.

| g | v | f | p | Mean KL | Target loss | Changed top | Changed at gap ≥1 | Third digit rows |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 18 | 8 | 16 | 0.002669 | 0.156856 | 242 | 3 | 242749 |
| 16 | 20 | 8 | 18 | 0.002387 | 0.156610 | 217 | 1 | 604641 |
| 16 | 20 | 10 | 20 | 0.002461 | 0.156661 | 229 | 2 | 1020840 |
| 16 | 22 | 8 | 20 | 0.002498 | 0.156866 | 237 | 1 | 1020869 |
| 18 | 18 | 8 | 16 | 0.001494 | 0.155781 | 178 | 0 | 242869 |
| 18 | 20 | 8 | 18 | 0.001350 | 0.155564 | 169 | 0 | 604708 |
| 18 | 20 | 10 | 20 | 0.001337 | 0.155332 | 165 | 0 | 1020970 |
| 18 | 22 | 8 | 20 | 0.001305 | 0.155537 | 180 | 0 | 1020959 |

Only g16 changed a high-gap winner. The g18,v18,f8 arm has +0.000084 [+0.000007,+0.000161] KL relative to r20 and a target loss difference of −0.000197 [−0.000713,+0.000303]. The wider g18,v20,f10 arm has KL difference −0.000073 [−0.000165,+0.000014] and loss difference −0.000645 [−0.001069,−0.000227].

## Scope and accounting

Each new arm covered 1308492 normalization rows and 1974583296 FFN sites. No score-window fallback, high direction beyond signed 16 bits or attention address overflow was observed. The largest absolute direction was 32523, the largest attention address 100571. The exact p16,h10 arm needed lower-divisor corrections on 13 rows with 229 changed entries. Its 2771849216 direct coordinate range occurrences compare with 3511702528 at p20,h10. This is a 21.1% drop in these unpadded occurrences. It excludes the direction source, window, sparse correction, histogram, model and other stages. The analogous range count at p14,h10 is 2683133952. The FFN arithmetic counters do not describe proof leaves. A single raw activation lookup needs its own alphabet, membership and terminal.

[Driver and controls](../../bench/akita-opening-chain/research/prefix-history/README.md), [full rows](../../bench/akita-opening-chain/results/prefix-history/items.csv), [aggregate](../../bench/akita-opening-chain/results/prefix-history/summary.csv) and [paired comparisons](../../bench/akita-opening-chain/results/prefix-history/paired.csv). These are fixed-input fit and structural counts. No time ratio, task-level quality, assertion that a supplied answer would be generated or security result follows.
