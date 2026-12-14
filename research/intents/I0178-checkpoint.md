---
id: I0178
from: [I0001, I0152, I0154, I0164, I0169, I0175, F0722, F0726, F0829, F0836, F0837, F0932, F0980, F0981, F0982, F0989, F0990, O0034, O0041]
keywords: [GKR, checkpoint, product layer, quadratic interpolation, short witness, time-space tradeoff, grouped roots, Qwen3-0.6B]
---

# Can the largest products share a proof within the old working set?

[O0041](../observations/O0041-tree-peak.md) gives the memory constraints for joining pairs of the largest trees. Keep each block's shift and root. Join the four depth-25 trees in one batch too. The sixteen large subtrees then take seven calls instead of fourteen after [I0175](I0175-multiple-roots.md). At height 1,024 this should remove 4,381 extension elements or 70,096 bytes of arithmetic. Retain the two-opening execution so the model can be released before this phase. The one-opening schedule is a separate configuration.

[Time-Space Trade-Offs for Sumcheck](https://eprint.iacr.org/2025/1473) analyzes streaming versus materialization. [FlashProve §11.1](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md) packs calls by shape. Here the inputs persist as short words. Can we skip a level of *internal* products both on the way up and in the first message on the way down?

For a pair a let P(a) = (z−a₀)(z−a₁). On the way up, write only P(a)P(b) from each four-word chunk. On the way down the preceding endpoint pair is already fixed. For four adjacent pairs a,b,c,d, the first curvature is (P(c)−P(a))(P(d)−P(b)). Evaluate each difference from two integer differences because z² cancels within the block. Aggregate with the current suffix weights. After sampling r restore only the folded pair P(a)+r(P(c)−P(a)), P(b)+r(P(d)−P(b)). A change of shift between these pairs invalidates the cancellation. Require eight-word alignment, including at block boundaries. Keep the earlier two-round short leaf method at the last level.

Compare the same new proof with and without the skipped level byte for byte. Compare both to the smaller trees using the same commitments and public request. Count all extra passes over short words and time the regenerated coefficients and folded outputs. Test wrong root order, children, gap reads and the final openings. A smaller message alone does not show lower prover time or even lower peak memory.

## Result on the measured prefixes

[O0048](../observations/O0048-opening-peaks.md) compares the regenerated and retained pair levels in alternating order with the smaller trees. All 14 public files were identical across both producers. A lower peak on both examples comes at the cost of roughly half a second of additional proving. [I0186](I0186-cut-forest.md) examines a different division of work between the large and small levels.
