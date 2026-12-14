---
id: I0126
from: [I0001, I0088, I0092, I0093, I0094, I0101, I0102, I0104, I0115, I0117, I0118, I0124, I0125, F0416, F0430]
keywords: [quadratic extension field, squaring, four-digit lookup tables, gate sumcheck, range polynomial, LUT]
---

# Can quadratic extension field squaring and four-digit tables reduce gate and range check costs?

In the 1,024-position example in [I0124](I0124-prefill.md), excluding public intermediate processing, gate sums took 10.32 seconds and low-digit sums 2.67 seconds. Gate rounds 2 and 3 alone took 2.9 seconds each. Throughout all rounds 14 of 21 gate entries are eight-valued digits and the rest have 2, 4 or 5 values.

## Relation to known methods

- [Sable §9.2](https://arxiv.org/pdf/2611.14083#page=32) rereads short tables in round 2. We also draw on [Dao et al.](https://cs.nyu.edu/~zd2131/papers/26-speeding-ccs.pdf) for using small values and multiple rounds. Here we retain the [four digits of I0088](I0088-word-fold.md).
- [T-MAC](https://arxiv.org/pdf/2407.00088) replaces low-bit matrix products with small tables. Here tables include nonlinear polynomials within gates alongside linear evaluations. Input structure comes from digits before random weighting, but outputs may themselves be random field elements.
- Use [quadratic extension field squaring from Devegili et al.](https://eprint.iacr.org/2006/471.pdf#page=5). With basis u²=2 the components of (a+bu)² are (a+b)(a+2b)−3ab and 2ab. Multiplying two general elements requires 3 base-field multiplications even with Karatsuba. Increased additions and constant multiplications prevent direct conversion to wall time.

## An identity for arbitrary evaluation points

The signed eight-value check is R(x)=∏_{i=−4}^3(x−i). The [previous formula](I0101-range-cost.md) is q(q+4s+12) with s=x(x+1), q=s(s−12). Setting t=(x+1/2)² instead gives

    R(x) = ((t − 21/4)² − 21)² − 64t

Thus 3 squarings replace 3 general multiplications. This works from round 3 onward even when inputs are no longer small. Similarly recenter checks for 2, 4 and 5 values. Denominators 2 and 4 are base-field constants. No quotient rounding is involved.

## Round 2 tables

Given the first challenge r and current sample z, four original digits uniquely determine (1−z)((1−r)x₀+rx₁)+z((1−r)x₂+rx₃). Segment index k and branch j have 5×2=10 possibilities per coordinate. Ordered groups of 4 yield only 10,000 entries and all 9 samples total 90,000. Storing the 5 values for segment start, short start, correction, width and highest segment takes 7,200,000 B. Paired top digits take 4 values per coordinate, giving 256 entries across 4 coordinates. A simple four-digit lookup requires 2¹² entries.

Evaluate segment polynomials after interpolating each input’s digits. Looking up segment values first and interpolating the 4 results would compute something different. Keep gate tags, row weights and down partial evaluations outside these tables. This allows reuse across all panels of a request with common challenges. In round 3 segments alone would grow to 10⁸ entries. Consider also whether four-digit processing and extra table traffic erase the gain.

## Time to produce identical proofs

After checking [identities, reflection and cost conditions](../Akita/SquareCharts.lean), we permuted the 4 methods using a [measurement script](../../bench/akita-opening-chain/research/qwen-fold/attention-cost.py). The table reports medians of 4 runs per method from the [raw measurements](../../bench/akita-opening-chain/results/qwen3-fold/charts-times.csv). We used an M3 Pro, 4 host threads and Metal. Proving time includes reloading the model each run, recommitting and checking weights, reading prepared digits, recomputing public intermediates for verification, Akita opening and file output. It excludes trace generation, ordinary response generation and initial registration. Verification ran in a separate process. Peaks give process footprint in base-10 MB, distinct from dedicated GPU usage.

|Positions and predictions|Change|Gate round 2 s|Round 3 s|All gates s|Low-digit sums s|Proving s|Prover peak MB|Verification s|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|1,024 and 1,001|Original|2.917|2.943|10.342|5.072|38.415|4,225|2.955|
|Same|Squaring|2.876|2.621|9.662|4.731|37.380|4,238|2.965|
|Same|Tables|1.318|2.946|8.746|5.072|36.805|4,287|2.960|
|Same|Both|1.349|2.647|8.178|4.720|35.870|4,282|2.970|
|1,024 and 8|Original|2.917|2.945|10.326|2.684|30.920|3,584|2.925|
|Same|Both|1.349|2.648|8.172|2.512|28.585|3,551|2.895|
|54 and 17|Original|0.154|0.155|0.557|0.199|4.780|1,706|0.210|
|Same|Both|0.071|0.140|0.443|0.187|4.645|1,706|0.210|

All 48 runs matched the original public intermediates, commitment, reduction and Akita opening byte for byte and passed verification. At 54 positions we also compared against host computation. With 1,001 predictions, combining both changes cut overall proving time by about 6.6% and raised prover peak memory by about 56 MB. Table data itself takes 7,826,688 B. The process peak difference cannot be attributed entirely to the table. For round 2 alone the table-only method was faster.

With both changes enabled, comparing the two 1,024-position cases shows 7.285 seconds more for 1,001 predictions. Initial D aggregation took 2.407 seconds more, D sums 2.208 seconds more, D and H commitments 1.485 seconds more and next-round table construction 0.709 seconds more. H sums differed by 0.006 seconds. Independent stage medians need not add up. Prompts also differed. Next investigate [initial D and H aggregation](I0128-shared-bins.md) and [vocabulary reuse](I0131-head-cover.md).
