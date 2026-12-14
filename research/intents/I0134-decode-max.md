---
id: I0134
from: [I0001, I0084, I0085, I0099, I0124, I0127, I0129, I0131, I0132, I0133, F0499, F0545, F0550]
keywords: [vocabulary projection, greedy decoding, top-k, norm buckets, generation-time maxima, MLX, Metal]
---

# Can retaining 10 rounded scores during generation reduce vocabulary products at proving time?

Following [online aggregation and TopK](https://arxiv.org/abs/1805.02867) and [tiling for large vocabularies](https://arxiv.org/abs/2411.09009), keep the few values needed later as soon as scores become available. This task needs exact score bounds. Approximate probabilities would be insufficient. Group vocabulary weights into 10 buckets by registered norm. The top 1 determines the output ID. Can we group the remaining candidates in units useful to the proof?

Let Sᵢ include all input IDs seen so far and the winner just chosen. Under the [I0133](I0133-certified-head.md) condition that all winners, including the last, occur among the input rows, Sᵢ⊆S. In each bucket record the maximum rounded value v outside Sᵢ. Since every k∉S is still a candidate at this point, 1024v+511 bounds the raw integer inner product. A loose bound can miss opportunities for transfer.

For 1,001 outputs this adds 10×1,001×4=40,040 B. The record can be built before prediction assignment without retaining raw scores. The prover selects the assignment. The verifier needs no record. Even if falsely low values reduce the number of representatives, a check still constrains the difference between the verifier's bound and the actual matrix product.

If ordinary generation uses a different model, treat the record only as a selection heuristic. It may give invalid bounds. Count retries and the original per-position checks as well. One repetitive response cannot establish savings on responses in general.

## Measurements

See the [Lean conditions](../Akita/DecodeMax.lean) and [1,001 paired comparisons](../../bench/akita-opening-chain/results/qwen3-fold/readout-times.csv) using an [MLX Metal kernel](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.fast.metal_kernel.html). At each position with output already available, alternate the order of ordinary argmax and the version that adds maxima for 10 buckets. Both timings include retrieving the result. The latter also includes updating the seen-ID mask and appending to the record.

- Ordinary readout totaled 192.165 ms and the extended version took 249.438 ms, a difference of 57.273 ms. The difference was 27.165 ms over the 501 positions with ordinary readout first and 30.109 ms over the 500 with it second.
- The sequential inference section took 37.515 seconds in total. This included both readouts and separate checks of all values, so it cannot measure standalone generation speed.
- The [cross-check](../../bench/akita-opening-chain/results/qwen3-fold/cover-checks.log) matched all 10,010 maxima to the integer reference. Both paths emitted the same label at every position. All 149 hashes of the ordered rounded candidates also matched.
- The same 693 representatives were selected as when excluding all eventual IDs in advance and using all scores. The 8 public files and packed witness matched byte for byte. A false underestimate failed the recomputed difference check. An overestimate left no representative meeting the strict bound.

| Matrix products at proof time | All positions | Representatives only | Reduction |
|---|---:|---:|---:|
| Integer outputs before rounding | 504,409,472 | 457,613,184 | 46,796,288 |
| Original multiply-accumulates | 606,709,612,544 | 558,790,213,632 | 47,919,398,912 |
| Digit-decomposed multiply-accumulates | 1,515,853,709,312 | 1,386,426,925,056 | 129,426,784,256 |

The saving is about 30.8% of the final projection and about 7.9% of the original matrix products overall. This table excludes direct products for known rows, search inner products and gate proofs, among other costs. Finding the same assignment without generation-time maxima temporarily holds about 608 MB of raw scores. The record avoids that allocation. Peak memory need not fall by the full 608 MB.

[I0129 compares four methods](I0129-trace.md). Using previously generated maxima brought the all-scores result of 33.350 seconds and 3.921 GB to 32.920 seconds and 3.860 GB. Including extra generation-time readout leaves a difference of about 0.37 seconds.
