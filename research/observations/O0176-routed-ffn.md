---
id: O0176
from: [I0225, I0228, I0230, I0310, I0443, I0456, F3110, F3111, F3116, F3117, F3118, O0082, E03228, E03233]
keywords: [Maverick, routed Down, expert overlap, common direction, short products, hidden contraction, projection memory, Akita]
---

# Sharing a projected Down matrix on archived Maverick routes

Use the [verified 24-request routing trace](O0082-maverick-routes.md) to count one part of [I0456](../intents/I0456-routed-ffn.md). The comparison keeps every position. For each of 24 routed layers, one active expert has 8192 hidden coordinates and 5120 output features. Assume access to the active matrices, 16-byte extension values, compatible transcript draws and a common second projection of all three matrices. The three work estimates are

- One Down contraction per active request-layer-expert triple before the histogram.
- One Down contraction per distinct active layer-expert pair over the union, with a common output direction.
- In either case one more contraction along the hidden axis of all three matrices, 386,547,056,640 short-weight products. Count this even when the early Down calculation skips inactive experts.

The [schedule](../../bench/akita-opening-chain/research/routed-ffn/README.md) reproduced all 42 earlier support summaries. For 1024 positions the [window averages](../../bench/akita-opening-chain/results/routed-ffn/summary.csv) are below. Ratios average within-window ratios. Overlapping windows do not constitute independent trials.

| Requests | Separate uses | Union pairs | Ratio before histogram | Ratio including common second projection |
|---:|---:|---:|---:|---:|
| 1 | 1832.54 | 1832.54 | 1 | 1 |
| 2 | 3659.04 | 2169.09 | 0.593 | 0.884 |
| 4 | 7299.48 | 2471.81 | 0.339 | 0.708 |
| 8 | 14538.82 | 2697.88 | 0.186 | 0.502 |
| 16 | 29119.22 | 2826.89 | 0.097 | 0.314 |
| 24 | 43981 | 2871 | 0.065 | 0.227 |

All 24 requests at 1024 positions give 1,844,696,842,240 and 120,418,467,840 short products before the histogram. A fully dense shared calculation costs 128,849,018,880. Of 3072 pairs, 79 have one client and 2527 have five or more. Sharing only the low 10 feature coordinates of the multilinear point permits five partial products for each reused pair. This schedule adds 1,798,225,920 full-extension products for the separate upper directions. It uses a direct dot for single-client pairs. The sum of the generic rank caps min(clients,5) is 13515. The trace does not determine the realized rank of the directions.

For a schedule retaining all early projection tables of one layer together, the largest payloads are 316,014,592 bytes for separate results, 16,777,216 for the common direction and 83,886,080 for the low-coordinate alternative. Streaming entries changes memory and may change recomputation. The partial case excludes storing its final private answers. At just one position across the same 24 requests the two-stage ratio rises to 0.944. The second projection is expensive even when almost no expert is active.

These counts exclude inference, occurrence proofs, masks, synchronization, commitments, storage traffic, prover messages and verifier work. No claim is made that this change preserves the comparator’s arithmetic, routing on a new model, Fiat–Shamir security or measured latency.
