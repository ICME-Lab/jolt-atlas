---
id: O0025
from: [I0161, F0803, F0805, F0807, F0808, O0017, O0024]
keywords: [Akita, signed blocks, residual stream, Qwen3-0.6B, storage, physical footprint, sumcheck]
---

# The merged signed source lives across both early high-water intervals

In [O0024](O0024-channel-cut.md) the process sometimes reached its peak during the attention commitment and sometimes during the joint model proof. The residual stages already exist in both intervals. [Sharing their signed planes](../intents/I0161-state-words.md) eliminates a full set of 32-bit triples. This removes 717,225,984 logical bytes at height 1,024. The same low coefficients and high corrections still feed every reader. The quadratic check needs the full value (F0805). The four product leaves can instead use the low planes directly (F0803).

The first [full-height samples](../../bench/akita-opening-chain/results/state-words/storage.csv) were fresh processes on an M3 Pro with four Rayon workers, full retained projections and partial Metal acceleration. Initial token generation is excluded, tracing is included. Each test includes the [16-file comparison](../../bench/akita-opening-chain/results/state-words/paired.csv). Timings in this experiment are single local observations.

| Case | Previous peak B | Shared peak B | Process before s | Shared s | Verification s |
| --- | ---: | ---: | ---: | ---: | ---: |
| wiki00 | 6,625,394,752 | 5,985,827,776 | 62.96 | 63.11 | 0.45 |
| p1001 | 7,379,060,480 | 6,487,032,256 | 68.00 | 67.87 | 0.49 |

On wiki00 and p1001 the live sample after creation of all 171 signed source views equalled the live sample immediately before it, respectively 3,393,824,256 and 3,780,618,432 bytes. The corresponding first peaks came during attention commitment and the gate calculation. The peak difference for p1001, 892,028,224 bytes, is larger than the entire duplicate payload. The difference includes other allocation and scheduling effects. This does not establish an 892 MB saving on other devices.

All eight process peaks decreased. In the five height-1,024 cases the paired decreases ranged from 563,169,152 to 892,028,224 bytes with median 662,177,088. Paired changes in wall time ranged from −0.31 to +0.15 seconds with median +0.01. In three long cases the process first reached its maximum in the attention commitment. In pmax it did so at the joint opening. The p1001 peak was in the gate calculation.
