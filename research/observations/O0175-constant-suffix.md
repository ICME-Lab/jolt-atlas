---
id: O0175
from: [I0001, I0432, I0443, I0444, I0451, F3074, F3075, F3076, F3077, F3078, F3079, F3080, O0173, E03183, E03193, E03195, E03212, E03227]
keywords: [Akita, SwiGLU, constant suffix, homogeneous padding, byte identity, product tree, paired timing, independent verifier]
---

# The same FFN packets took less time to generate with implicit padding

Repeat the [2²¹ public FFN comparison](O0173-swiglu-proof.md) on the same 64 supplied prompt and response pairs and all 28 layers of Qwen3-0.6B. Hold the v16 arithmetic, public inputs and outputs, issued claims, challenge order and commitments fixed within each pair. The new [author](../../bench/akita-opening-chain/research/constant-suffix/README.md) materializes only the needed high blocks of each time axis in both the word products and occurrence fractions, restoring the ordinary dense nodes near the root. It keeps 23,168 of 32,256 padded time rows including all 22,956 real rows. All 17,375 targets are unchanged.

The [fixture](../../bench/akita-opening-chain/results/constant-suffix/check.csv) and all [128 paired real trials](../../bench/akita-opening-chain/results/constant-suffix/time.csv) had identical packet and side bytes within each mode. An original independent reader accepted every pair. Real packet plus side sizes average 1,163,552 bytes virtual and 1,163,600 activation. This test adds no reduction in bytes or reader work. The fixture ran alongside unrelated work and is excluded from timing.

## Complete requests

Use four Rayon workers on an Apple M3 Pro with no other research compute running during the sweep. Each method runs in a separate process. Alternate the author order by request with the opposite order for the other mode. Reverse mode order every two requests. Warm author time includes witness preparation. Values are means. Intervals use 30,000 paired request resamples for ratios of means. RSS is the per-process peak in decimal GB.

| Metric | Virtual full → compact | Ratio [95% interval] | Activation full → compact | Ratio [95% interval] |
|---|---:|---:|---:|---:|
| Warm, s | 3.627 → 3.137 | 0.865 [0.842,0.889] | 4.232 → 3.760 | 0.888 [0.867,0.911] |
| After preparation, s | 2.842 → 2.356 | 0.829 [0.800,0.859] | 3.397 → 2.936 | 0.864 [0.839,0.891] |
| Occurrence tree, s | 1.720 → 1.331 | 0.774 [0.738,0.812] | 1.674 → 1.303 | 0.779 [0.742,0.818] |
| Output projection and range, s | 0.523 → 0.431 | 0.823 [0.793,0.856] | 0.596 → 0.505 | 0.847 [0.816,0.880] |
| Process wall, s | 4.414 → 3.922 | 0.889 [0.869,0.909] | 5.024 → 4.550 | 0.906 [0.887,0.925] |
| RSS, GB | 1.643 → 1.625 | 0.989 [0.985,0.994] | 3.353 → 3.339 | 0.996 [0.994,0.998] |

## Where the saving appeared

Compact warm times were lower on 55/64 virtual and 57/64 activation requests. For the 34 with live rows at or below 75% of padded rows, both modes improved on every request. Ratios were 0.797 [0.781,0.815] and 0.827 [0.811,0.844]. Above 75% they were 0.959 [0.946,0.974] and 0.976 [0.964,0.988], improving on 21/30 and 23/30 respectively. Only three requests needed all blocks. Their intervals include one. No per-request choice was fitted.

With the compact process first and last the virtual ratios were 0.881 and 0.851. The activation ratios were 0.879 and 0.899. Within-sweep comparisons help with system variation. Machine load and thermal conditions can still affect the [effects](../../bench/akita-opening-chain/results/constant-suffix/effects.csv). The improvement applies to this author for an isolated FFN statement. It does not authenticate adjacent layers, measure a committed model opening or establish a full inference speedup.
