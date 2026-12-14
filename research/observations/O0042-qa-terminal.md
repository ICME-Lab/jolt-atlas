---
id: O0042
from: [I0150, I0159, I0160, I0165, I0168, I0174, I0178, F0787, F0788, F0853, O0023, O0037]
keywords: [Qwen3-0.6B, attention, terminal values, four planes, Akita, proof size, linear form]
---

# Most attention terminal values are used linearly before the packing draw

On the [wide p1001 proof](../../bench/akita-opening-chain/results/wide/compare.csv) the attention arithmetic stream is 342,752 bytes out of a packet of 766,633 bytes. This is the Q10 prefix with T = 1,024 and 1,001 greedy checks. The [message offsets](../../bench/akita-opening-chain/research/causal/check.py) account for 28 × 184 evaluations in one exchange, 82,432 bytes at 16 bytes per extension element. These are field evaluations, not the original hidden states.

In the [attention reader](../../bench/akita-opening-chain/research/qwen-fold/qa_reads.rs), the original final exchange happens after the low channel and row points are bound. All 184 values contribute to the result. The first 24 raw query and key planes per layer also enter squares and the subsequent scale check. For the other 160, a low value plus its already supplied high correction is multiplied by a coefficient determined by the earlier transcript. The code only then projects each four adjacent values to one evaluation for the Akita opening.

The scalar range histograms, high correction values and intermediate gap messages belong to different exchanges. The numbers here say nothing about the price of authenticating fewer low values or the peak during an earlier phase.
