---
id: O0023
from: [I0159, F0785, F0787, F0790, F0791, O0022]
keywords: [linear projections, quotient planes, sumcheck, memory footprint, causal attention, prover time]
---

# Both quotient passes together were much shorter than the work removed from the read reduction

The first two full-height [Q10 cases](../../bench/akita-opening-chain/results/planes/compare.csv) used the same grouped proofs as in [O0022](O0022-key-fold.md). For each layer the prover contracted 64 signed quotient planes into two tables and kept all the original signed words for individual reads. The projection and terminal revisit clocks are parts of the inclusive read clock. Both requests have 1,024 causal positions and no padding. The former uses a WikiText-2 prompt. The latter starts with 24 tokens and proves a fixed prefix. Only the prover code changed. All 16 files in each public directory were identical to the corresponding control.

| Case | Projection (s) | Revisit (s) | Reads before (s) | Reads after (s) | Process before (s) | Process after (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| wiki00 | 0.116 | 0.052 | 11.798 | 7.518 | 77.56 | 72.64 |
| p1001 | 0.117 | 0.053 | 11.795 | 7.412 | 83.70 | 76.51 |

The changed tables require 117,440,512 bytes of extension coordinates instead of 469,762,048 at the first materialization. The old layout revisited the signed source four times at this height. The replacement visits it twice. An equality vector at the final point uses 2,097,152 bytes. Neither process peak tracked this reduction. Peak bytes rose from 6,458,786,496 to 6,545,916,608 for wiki00 and from 7,372,916,352 to 7,511,066,688 for p1001. Each is one macOS process on an M3 Pro with four Rayon workers and partial Metal acceleration. These are host read reductions. They do not establish performance on a dedicated GPU.

This leaves over seven seconds in the read reduction in each example. [The other 120 planes per layer](../../bench/akita-opening-chain/research/qwen-fold/qa_reads.rs) include 24 raw inputs to squared norms. The other 96 are linear in that reduction. The normalized planes also share a public rotary coefficient array within a layer.

Across [all eight requests](../../bench/akita-opening-chain/results/planes/reads.csv) the five at height 1,024 took 7.073–7.518 seconds for reads, down from 11.710–11.812 seconds. The largest packet case pmax uses representative coverage. The p1001 case covers all 1,001 fixed predictions. The two height-64 timings moved in opposite directions. The fresh files also passed [independent replay](../../bench/akita-opening-chain/results/planes/replay.log) with the previous verifier, including an exact reconstruction of the grouped archive.
