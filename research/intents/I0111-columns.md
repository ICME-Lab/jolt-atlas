---
id: I0111
from: [I0001, I0011, I0013, I0017, I0030, I0077, I0083, I0098, I0103, I0104, I0105, I0106, I0110, F0288, F0294, F0298]
keywords: [Akita column grouping, shared evaluation point, partial evaluations, sparse Fold, Qwen3-0.6B, memory footprint]
---

# How many Akita groups should hold the 38 weight tables opened at one point?

The [current reduction](I0103-aligned.md) uses one point in 24 variables for all weights. Even though layers have separate polynomials, registration and opening occur at the same times. We can commit to them together from the outset. The seven digit tables per request meet the same conditions. When handling two requests together, the trailing coordinates of the digit evaluation points differ, so we keep digit groups separate across requests.

## Existing methods

- [Jolt’s Akita integration](https://jolt.a16zcrypto.com/how/akita.html) places multiple columns in one group and opens each column’s value at the same point. It needs neither column selection variables nor extra randomness. Following the [Akita API](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/usage/commitment-api.md), group columns with matching width, variable count and point. Commit to weights at registration and digits per request.
- [Akita’s handling of multiple groups](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/advanced-relation-layouts.md) retains a separate response per group even when opening several groups together. The existing 45-group configuration for one request already uses a single batch opening. We change group boundaries determined at commitment time. We assume no subsequent addition of commitments.

## Which terms shrink and which remain?

Following the [witness length calculation](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-params/src/witness.rs#L1020-L1052), place n tables in one undistributed group. Ring dimension D, position count P and block count B per polynomial satisfy DPB=2²⁴. Let a, f, e and t count inner, response, partial evaluation and outer digits respectively, h count rows of A and w count base-field coefficients per partial evaluation.

- Folded response digits total Z=DPaf. Each group produces one response.
- Partial evaluation digits total E=nBwe and inner image digits total T=nBDht. Both cover all polynomials.
- Combining n tables at fixed parameters saves (n−1)DPaf. In practice the randomness count, response bound, digit counts, matrices and next-stage layout change. Increasing DP grows Z and shrinks E and T. First compare schedules that pass verification.

To assess speedups, examine the root, recursive stages, registration, full input scans, shared row reductions, auxiliary values and per-request memory separately. The Q and K replacement in [I0110](I0110-rotation.md) is independent. We isolate grouping with identical inference, public values and randomness order.

## Configuration on the actual model

We applied [proved formulas F0356–F0369](../Akita/Columns.lean) to the fixed Q10 Qwen3-0.6B model. Each of the original 38 tables has 16 tiles, with zeros at the end of each layer and the final vocabulary table. Repacking 15 tiles from each of 28 layers and 149 vocabulary tiles fits 569 tiles into 36 tables. The last vocabulary tile has 384 live rows. Interleaving the last two tiles by row gives 1,137.5 MiB including paired zeros. The original uncompressed input took 1,136.75 MiB. Weight storage itself sees little saving here.

Reducing 10 row axes followed by the low 4 column axes leaves 1,024 extension-field values per table. The remaining 6 column axes and low tile axis correspond to a degree-128 subring. Pair the tiles before arranging rows and use the remaining 3 tile axes for blocks. The 84 down coefficients occur at offsets 12, 13 and 14 from the start of each layer, so their locations remain unambiguous after removing empty tiles. We updated evaluation point order and the registration and proof domains, retaining verification of older proofs under their original domain.

|Single-request configuration|Groups|Z|E|T|Adjustment|Root outputs|Total outputs across 6 subsequent stages|Partial evaluations|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Register 38 and 7 tables individually|45|68,157,440|14,868,480|118,767,616|5,328,896|207,122,432|11,385,344|337,920|
|Separate weights, digits grouped into 4 and 3 tables|40|63,963,136|28,655,616|114,081,792|4,843,520|211,544,064|11,464,192|651,264|
|38 weight tables and 7 digit tables|2|22,020,096|2,027,520|16,220,160|217,088|40,484,864|6,818,944|46,080|
|Weights packed into 36 tables and 7 digit tables|2|22,020,096|1,937,408|15,499,264|217,088|39,673,856|6,768,256|44,032|

Most of the effect comes from moving from 45 groups to 2. Packing 38 tables into 36 reduces root outputs by another roughly 2%. In the 40-group case E grew and the total exceeded that for 45 groups. Fewer groups need not run faster. Planner estimates include predicted setup costs. These quantities use different units from GPU runtime and peak memory.

## What decreased?

For the [measurements](../../bench/akita-opening-chain/results/qwen3-fold/column-peaks.csv) on an Apple M3 Pro we started three fresh processes per method. Each registered the model anew and then proved the Japanese and English requests in sequence. We read weights only once, used Metal for row reduction and Akita’s standard sparse Fold, shared partial evaluations and fixed row splitting and digit expansion depth at 7 for both methods. Outputs matched the reference data for each method.

|Median macOS peak|45 groups|2 groups|Reduction|
|---|---:|---:|---:|
|peak memory footprint|2,807,374,528 B|1,512,625,536 B|46.1%|
|maximum resident set size|3,215,114,240 B|1,877,377,024 B|41.6%|

In the same checks median GPU times for row reduction were 18.34 ms and 17.60 ms for Japanese and 16.63 ms and 16.97 ms for English. Neither method was conclusively faster. The peaks cover the entire proving process on a system where host and GPU share physical memory. Weight layout, registration handles, allocation, root and subsequent stages all change together. Individual contributions, separate VRAM usage, resident memory including Trace and comparison with FlashProve remain unmeasured.

In [actual transmitted bytes](../../bench/akita-opening-chain/results/qwen3-fold/column-size.csv), fixed weight commitments fell from 9,728 B to 256 B. Per-request digit commitments, reduction and Akita opening together fell from 86,741 B to 83,679 B for Japanese and from 86,723 B to 83,955 B for English. Public auxiliary values stayed at 9,059,096 B and 9,411,176 B. The roughly 81% reduction in root outputs does not translate into a proportional reduction in whole proof size.

An independent verifier received only eight files covering public input, model constants, registration, catalog, auxiliary values, digit commitments, reduction and opening. It rejected 131 mutations for Japanese and 130 for English. Separate checks swapped the first two values in each group and changed the point for just one column. Group construction rejects mismatched points. Standard computation with uncompressed weights, GPU computation with compressed weights and reuse with the file detached produced identical complete proofs. Tests regenerating bad witnesses rejected three input row mutations and two gate mutations and accepted an alternative representation of zero.

We compared [the weight Fold computation itself](I0112-lanes.md) separately.

## Results of changing the partition

Across [82 standard schedules](../../bench/akita-opening-chain/results/qwen3-fold/columns.csv) we compared 41 variants each for one and two requests. We capped the opening radix search at 3. We split the 38 registered tables at maximum group widths of 1, 38, 19, 10, 8, 6, 5, 4, 3 and 2 and each request’s 7 tables at widths of 1, 7, 4 and 2. We added a variant packing the weights into 36 tables and keeping each request’s 7 together. All met standard verification conditions and allowed reloading the saved catalog.

For both request counts the 36- and 7-table layout minimized root outputs and partial evaluations. With one request, the 38- and 4-table configuration reduces subsequent stages to 6,633,856 outputs but adds 2,799,616 root outputs. With two requests, the 19- and 7-table configuration reduces estimated setup from 3,145,728 to 2,973,696 but increases root outputs from 45,721,600 to 59,809,792. This establishes neither optimality beyond the search nor minimum runtime or memory.
