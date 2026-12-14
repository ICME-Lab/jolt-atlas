---
id: I0128
from: [I0001, I0088, I0101, I0102, I0104, I0117, I0118, I0124, I0126, I0127, F0406, F0414, F0430]
keywords: [split-eq, shared histograms, mirror symmetry, delayed modular reduction, digit sumcheck, gate aggregation]
---

# How much aggregation can low digits and gates share in the first two rounds?

The long response in [I0127](I0127-long-reply.md) requires 270 polynomials of 24 variables with 3-bit digits. For the 156 low-digit D polynomials, grouping four-digit words by reflection gives 2,048 classes. Each table contains 2²² words, each multiplied by a coefficient depending on the same point τ. Each gate H has 2¹⁶ words per tile.

Following [Jolt’s split-eq](https://jolt.a16zcrypto.com/how/optimizations/eq.html) and [Dao et al. §6](https://cs.nyu.edu/~zd2131/papers/26-speeding-ccs.pdf), split the coefficients for the remaining 22 axes. Match computation to the registered digit order so that after excluding the low 2 axes selecting a group of 4, the next 16 axes have the same shape as the gates. Multiply by factors for the high 6 axes later. Retain symbol checks and signs for small gates with 2, 4 and 5 values.

    M[d,k] = Σ_b eq(τ[18..24], b) Σ_i eq(τ[2..18], i) [mirror(word[d,b,i])=k]

Here d is the table, b a tile of 2¹⁶ words and k the word selected by reflection. Each D table replaces 2²² products with 64×2048 products. Later computations also use M[d,k] before multiplying by challenges that combine tables. Signed numerical terms and winner corrections cannot use the same grouping. Compare host parallelism alone against the additional split and measure combined GPU and host times including preparation and subsequent work.

See [Lean F0510–F0520](../Akita/SharedBins.lean). For D alone in the long response, the underlying inner products for range terms aggregated by reflection drop from 654,311,424 to 20,447,232. Combining all tables before retaining per-table values would prevent later reads with different coefficients supplied afterward. Compute range and numerical checks in one scan while retaining signs for the latter.

Numerical terms use 2,617,245,696 digits. Each column has at most 16,384 summands. Accumulate canonical representatives in 128 bits, then multiply the high 64 bits by 59, add to the low bits and subtract p=2⁶⁴−59 once if necessary. F0518 assumes a total below 2⁸⁰. We retained existing checks for signs in H’s small alphabets and five-value reflection.

## Four methods on the same long response

See [all measurement rows](../../bench/akita-opening-chain/results/qwen3-fold/bins-times.csv). With [both I0126 changes](I0126-square-charts.md) enabled we ran 4 cycles so each method appeared once in each execution position. We used an M3 Pro, 4 host threads and Metal with a batched trace already available. Units are seconds except for proving process peaks in base-10 MB. Each column’s median was computed independently.

|Method|Initial D|Initial H|Proving|Peak MB|Verification|
|---|---:|---:|---:|---:|---:|
|Original|5.226|2.899|35.885|4,335|2.960|
|Parallelize across tables|1.375|0.794|29.975|4,276|2.950|
|Parallelize and share 16 axes|0.920|0.790|29.495|4,301|2.955|
|Also delay reduction|0.877|0.794|29.465|4,315|2.955|

All 16 runs across 4 methods matched every byte of the original proof for 1,001 predictions and passed independent verification. Of the 6.420 seconds saved in proving, parallelism alone saved 5.910 seconds. After parallelization, changing the D formula contributed 0.456 seconds and delayed reduction another 0.043 seconds. Nearly all H improvement came from parallelization. The last two methods had similar total times, so delayed reduction cannot be called consistently faster. Gate sums still took 8.188 seconds, low-digit sums 4.730 seconds and digit commitment 5.514 seconds.

We also ran 4 cycles of the same 4 methods at 54 positions and 17 predictions. Median proof times in order were 4.650, 4.450, 4.425 and 4.425 seconds. Verification took 0.210 seconds throughout. The final two methods showed no difference in overall savings. All 16 runs here also matched the original proof. Even the short example includes rereading the same model.
