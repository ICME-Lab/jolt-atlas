---
id: O0131
from: [I0390, F2617, F2644, F2650, O0082, O0120, E02757, E02758, E02759]
keywords: [mask rank, Frobenius, signed challenge, activation distribution, feature layout, Qwen3, routed expert, response size]
---

# The same activation proof exposes very different masks before and after the feature reduction

The [replay](../../bench/akita-opening-chain/research/twisted-prices/README.md) recovered the Qwen3-0.6B Q10 MLP inputs for 54 positions, matching [1,548,288 down values](../../bench/akita-opening-chain/results/twisted-prices/q10.csv) after rounding. Work modulo 2⁶⁴−59. Split each of gate/up and down into d=2,4,8,16,32,64 consecutive channel blocks. Take the first and last position and a multilinear token reading at all twos with zero padding to 64 positions. At [all 1008 combinations](../../bench/akita-opening-chain/results/twisted-prices/ranks.csv) the rank was min(d,h/d), and the lag space for unrestricted weights had dimension 2d−1. In particular d=64 gave ranks 16 and 48 with the same dimension 127.

The control using the equality polynomial on features had rank one and dimension d for each whole-bit split. For the down projection split the 3072 entries into three 1024-wide pieces and select the same block bits in every piece. Splitting that same truncated equality polynomial at consecutive boundaries of 3072/d gave rank two at d=2 and three at every other tested d.

In the [Maverick support trace](../../bench/akita-opening-chain/results/twisted-prices/routes.csv), grouping the experts into 32 consecutive groups occupied all groups in 296 of 576 single requests by layer and in 23 of 24 batch layers at 1024 tokens. Support alone cannot determine rank.

## One row draw followed by one channel draw

Minimize [logical bytes per layer](../../bench/akita-opening-chain/results/twisted-prices/best.csv) under [I0390](../intents/I0390-twisted-prices.md). Shared columns use separate symbols on each of d blocks. Full uses maximum rectangular rank. One needs a separable mask.

| Shape | Shared, full | Twist | S, d for twist | Shared, one |
|---|---:|---:|---:|---:|
| Q10 gate and up | 309,248 | 208,896 | 128, 8 | 108,544 |
| Q10 down | 571,392 | 499,712 | 256, 32 | 178,176 |
| Routed gate and up | 25,425,920 | 54,845,440 | 256, 40 | 3,143,680 |
| Routed down | 33,552,384 | 100,917,248 | 256, 32 | 3,799,040 |

The pivot bound limits a single symbol at small S. For example [no signed shell](../../bench/akita-opening-chain/results/twisted-prices/shell.csv) passed that bound at S=128 and d=16. The smaller Q10 gate/up twist also costs 35,389,440 bytes per layer for the optional full signed 64-bit norm table, exceeding the 12,582,912 raw i16 bytes. Its estimated RMS is 25,292 per response coefficient against a triangle cap of 854,261,760. Weighted products in the Q10 down example rise from 3,145,728 to 25,165,824 in the direct construction of the pre-draw values.

[Two exact integer checks](../../bench/akita-opening-chain/results/twisted-prices/identity.csv) on the first 256 gate rows matched the full twisted reading, detected a changed middle coefficient and recovered both response norms from the lag tables. No security or runtime conclusion follows. These are isolated logical quantities. The work of reaching a common feature point, transport, recursive openings, range checks, binding and retries remain separate.
