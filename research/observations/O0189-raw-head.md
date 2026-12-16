---
id: O0189
from: [I0419, I0425, I0457, I0471, I0474, F3250, F3251, F3252, F3253, O0188, E03365, E03366, E03367, E03368]
keywords: [raw QK, projected energy, gain weighted Gram, spectral certificate, head scales, Qwen3-0.6B, signed integer]
---

# The absolute Gram bound covers all 672 Q10 heads

Round the original BF16 Qwen3-0.6B Q and K projection weights to integer codes at four power-of-two scales. Keep the hidden gains at Q10 and assume a hidden normalization with the [mass-five error guarantee](../intents/I0471-small-norm.md). Each of the 28 layers has 16 query and eight key heads. [The registration certificates](../../bench/akita-opening-chain/results/raw-head/bounds.csv) use each 128×1024 integer head separately. The first two miss counts below require no input sample.

| Weight scale | Frobenius misses | Gram misses | Layers with a Gram miss | Largest Gram cap |
|---:|---:|---:|---:|---:|
| 1024 | 76 | 0 | 0 | 11,153,664,487,160,857,600 |
| 2048 | 164 | 50 | 4 | 44,620,863,078,834,201,600 |
| 4096 | 270 | 129 | 7 | 178,476,350,546,049,040,384 |
| 8192 | 381 | 241 | 13 | 713,886,328,787,236,163,584 |

A miss means the upper bound reaches the characteristic. It says nothing by itself about an actual wrap. Require the relevant per-layer error condition, including the canonical signed state split, in addition to the registration result. The [formal cap](../intents/I0474-raw-head.md) is independent of whether the frozen inputs are representative of new runs.

## What a conditional certificate adds

Separately, recompute the q16 nonadjacent inputs at the original attention entry states of the [ten replays](O0188-small-norm.md). These include the related pmax and p1001 runs. In 8,462 positions per head, or 5,686,464 head rows total at each precision, try r(W)‖Y‖² when both model-only caps fail. For remaining rows split the input at |g|>8192 and add integer ceilings of the two projected radii before squaring. At weight scale 4096 the first extra test leaves 981,114 unresolved rows. The split leaves 908,612. Projecting the 981,114 rows directly gives maximum S of 3,232,368,778,346,100,798 with no wrap.

The [summary](../../bench/akita-opening-chain/results/raw-head/summary.csv) records conditional counts separately. Direct projections are only run on conditionally failing sets for a head with at least one remaining split miss. A zero in the peak column with no checks is an empty sample. See the [scan](../../bench/akita-opening-chain/research/raw-head/README.md) for exact accumulation and source checks. There is no measurement of changed downstream trajectories, attention quality or prover time.
