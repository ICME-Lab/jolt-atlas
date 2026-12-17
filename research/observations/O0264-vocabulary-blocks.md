---
id: O0264
from: [I0099, I0278, I0485, I0559, I0560, I0563, F3802, F3803, F3804, F3805, F3806, F3807, O0261, E03959, E03960, E03961, E03962, E03963]
keywords: [Qwen3-0.6B, Akita, vocabulary projection, block moment, ordered prefix, range test, sparse read]
---

# One coarse projection supports three different vocabulary certificates

On the [same 64 once24 requests](O0261-connected-claim.md), repeat the raw projection of every candidate at each of 17,375 positions. Check all three outsider ceilings and the exact twenty-entry order. Keep the same model, output positions, integer rounding and sampled decision. Every test passed. This validates the certificates for the previously evaluated decisions, including mismatches with the supplied response.

For [I0563](../intents/I0563-vocabulary-blocks.md) choose the same s=524288 on every row. The maximum observed squared norm of the auxiliary query was 182804, the largest absolute coordinate was 272 and e never exceeded 10. Registered radii ran from 310 to 1414. Count 2,639,888,000 comparisons for a plain projection, including all leaders, before accounting for displacements.

| Public decision information | Leaders | Extra exact scores | Dyadic 16-bit words | Square sites | Tree bits |
|---|---:|---:|---:|---:|---:|
| Twenty ranked entries | 347500 | 3541062 | 638372778 | 2561954732 | 578782019 |
| Shortest ranking-only decision | 44264 | 139871 | 231340512 | 2637131344 | 209338059 |
| Shortest derived-cap decision | 27149 | 47885 | 157867626 | 2638992692 | 136795847 |

At the last setting, 261,998,248 plain residuals exceed the 16-bit maximum. Only 6,746 of these remain direct. The 78,486,159 maximal passing blocks take two words each and 895,308 sites stay direct. Fixed blocks of 16 with direct fallback need 369,760,896 words. They permit a simpler layout. Choosing one of seven scales independently at each query by minimizing words plus twice the extra count yields 142,514,962 words and 29,330 extra exact scores. That oracle requires a search.

The same fixed setting touches 32,429 exact pairs outside the tied input IDs. Deduplicating within each request leaves 16,338 request-ID pairs in 3,452 request-tiles, for 641,564,672 terms under the [row-first model](../intents/I0099-row-first.md). The 16.72-fold word ratio ignores these terms, all quadratic reductions, displacement lists, masks, public prefix and norm data, padding and authenticated openings. A narrower certificate can still be slower. No prover time or security conclusion follows.

See [method](../../bench/akita-opening-chain/research/vocabulary-blocks/README.md), [registration](../../bench/akita-opening-chain/results/vocabulary-blocks/weights.csv), [by request](../../bench/akita-opening-chain/results/vocabulary-blocks/items.csv), [fixed scales](../../bench/akita-opening-chain/results/vocabulary-blocks/summary.csv), [choices](../../bench/akita-opening-chain/results/vocabulary-blocks/choices.csv) and [oracle totals](../../bench/akita-opening-chain/results/vocabulary-blocks/oracle.csv).
