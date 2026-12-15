---
id: O0120
from: [I0301, F2078, F2080, F2085, F2096, F2107, F2109, F2112, O0113, O0115, E02433, E02434]
keywords: [mixed orbit, retained state, model images, selector width, signed projection, weight histogram, Qwen3, Maverick]
---

# Minimizing retained projection bytes changes the preferred contraction

[The integer screen](../../bench/akita-opening-chain/research/orbit-prices/README.md) uses [two matrix families for each workload](../../bench/akita-opening-chain/results/orbit-prices/inputs.csv). For each family use one separable application mask, a fresh selector per row group and layer, 129 bits of index capacity for the fixed discrepancy and at most 2³⁰ intended signed words. The two families here are gate/up and down. Their layers number 28 in Q10 and 24 for the routed weights. M is an observed Q10 bound and a signed-width envelope on the routed tensors.

## Where the minimum changes

[The logical screen](../../bench/akita-opening-chain/results/orbit-prices/minimum.csv) uses 4≤S≤1024 in powers of two. L means transposition and R keeps the original rows. P represents extension partials and Z the retained signed outputs across all layers. The image columns use two polynomials of 1024 coefficients per 2²³-word block, from one [existing catalog](../../bench/akita-opening-chain/results/coded-rows/plans.csv). They assume disjoint aligned blocks across layers and the same placement across repeated tests. Products are upper bounds for direct term-by-term evaluation.

| Workload and choice | P+Z bytes | Fixed image bytes | Projected image bytes | Direct products |
|---|---:|---:|---:|---:|
| Q10 logical | 14,336,000 | 557,842,432 | 2,752,512 | 29,595,009,024 |
| Q10 first contraction | 36,241,408 | 161,480,704 | 3,670,016 | 23,253,221,376 |
| Q10 fixed 31 shifts | 22,020,096 | 73,400,320 | 917,504 | 16,382,951,424 |
| Q10 including both image lengths | 34,865,152 | 29,360,128 | 917,504 | 33,822,867,456 |
| Routed logical | 931,135,488 | 6,039,797,760 | 786,432 | 140,187,732,541,440 |
| Routed first contraction | 1,050,673,152 | 10,468,982,784 | 786,432 | 148,434,069,749,760 |
| Routed fixed 31 shifts | 1,107,296,256 | 4,026,531,840 | 786,432 | 47,931,835,023,360 |
| Routed including both image lengths | 1,119,879,168 | 3,019,898,880 | 786,432 | 64,939,905,515,520 |

In the logical comparison Q10 uses L with (a,b,t)=(1,8,5) and (16,2,1). Neither choice can take the first completed contraction directly. The routed pair uses L with (64,1,1) and R with (1,64,1). Both have [squared radius 68 at cap two](../../bench/akita-opening-chain/results/orbit-prices/powers.csv). Their uniform digits are respectively six in radix 5 and five in radix 7. The 31-shift option uses four in radix 11 for both. Its logical size is larger but its direct work bound is about a third as large. The earlier [coded-row experiment](O0115-coded-rows.md) had a different registration and sampling problem. Lowering the logical size alone has not shown which projection is cheaper to authenticate.

## Using the actual distributions

All 196 Q10 matrices matched the [published order and digest](../intents/I0053-weight-digits.md) and archived ranges. For each selected layout the upper digit uses the weighted threshold bound of I0301 in each row group. In [the two logical layouts](../../bench/akita-opening-chain/results/orbit-prices/depth.csv) this lowers Z from 7,913,472 to 5,367,136 bytes, with a possible 107,520-bit map at registration. A map specifying each depth also needs a binding to the integers, order and physical layout. The [per-layer counts](../../bench/akita-opening-chain/results/orbit-prices/masks.csv) include every active orbit before each split.

Only aggregate moments were used on the routed families. They give an upper bound of 467,565,440 bytes for Z in the two logical layouts, down from 553,648,128. The analogous moment bound for those Q10 layouts does not improve on the uniform charge. It would miss the observed saving.

The enumeration compares representations within [a restricted class](../intents/I0301-orbit-prices.md). It does not price a complete application, hashing, sign sampling, a distinct mask per client, interaction, additional passes for the partials, or proof of the image equation. It assumes the selected digit occupies a physical W16 slot and has not produced a catalog for these cases. Image lengths are neither mandatory wire traffic nor measured peak memory. No timing comparison, general lower bound or end-to-end security follows.
