---
id: O0015
from: [I0151, O0002, O0014]
keywords: [Qwen3-0.6B, RMSNorm, interval encoding, Zstd, byte shuffle, communication, tied maximum, lossless compression]
---

# A checked label still saved bytes after ordinary lossless compression

On the M3 Pro comparison of Q10 requests, the [interval encoding](../intents/I0151-root-interval.md) preserved the selected keys, norm multipliers and quotient counts of [shared attention](../intents/I0150-shared-attention.md). The paired runs used the same request, model, digit commitment, signed attention commitment and residual side information. All measured labels fit the three-byte form, including the dummy rows. Other inputs may trigger the longer escape.

For wiki00 the 688,128 padded Q and K row energies went from 5,505,024 to 2,064,384 bytes. The interval version added 2,097,152 factors to the range products, including padding, and 35,328 bytes to the reduction. The lengths of the challenge-dependent proofs also changed. All ten files together fell from 18,210,358 to 14,804,755 bytes. Proving peaks were 8,977,209,472 and 9,741,129,728 bytes in these two single runs. The latter is not evidence of a memory saving.

| Whole request after byte shuffle and Zstd | Residual only | Shared with energies | Shared with labels |
|---|---:|---:|---:|
| 1,024 inputs, one prediction, wiki00 | 209,640,850 | 10,164,126 | 8,538,144 |
| 1,024 inputs, 1,001 predictions, p1001 | 208,542,630 | 9,896,520 | 8,291,600 |

We applied Blosc 1.11.4 with Zstd 1.5.6 at level one to successive 8 MiB chunks of hints, state and qa, counting the other files in full. Both compressed and uncompressed totals exclude the public request and reusable registration material. Each of the four [fixed transforms](../../bench/akita-opening-chain/results/interval/transport.csv) reduced the packet further with labels on each of seven paired requests, by 28,834 to 1,625,982 bytes compared with applying the same transform to energies. Each transform round-tripped to the original SHA-256. No compression is required by the proof format.

See the [wire sizes](../../bench/akita-opening-chain/results/interval/compare.csv), [dense recomputation](../../bench/akita-opening-chain/results/interval/audit.csv) and [replay instructions](../../bench/akita-opening-chain/research/causal/README.md). The extra wiki23 case tested a tied maximum. It is absent from the paired comparison. These measurements concern communication on these particular inputs. The selected indices, intervals and sparse corrections are still disclosed.
