---
id: I0102
from: [I0052, I0088, I0095, I0096, I0098, I0101, F0206, F0238, F0241, F0267, F0271]
keywords: [mixed moments, range polynomial, binomial expansion, sumcheck, Metal]
---

# Can four-digit tables and 25 mixed moments produce round three without using every eight-digit address?

Let x,y be evaluations of four digits at the first two challenges. For the signed check R at the next point t, changing variables to X=2x+1 and Y=2y+1 leaves only even total degrees. With Z=(1−t)X+tY, 256 R((1−t)x+ty) equals (Z²−1)(Z²−9)(Z²−25)(Z²−49). We need the 25 sums Σ w XʲYᵏ where j+k is 0,2,4,6,8.

Aggregate Mₐₖ=Σ w Yᵏ for each left four-digit address a. The 4,096 possible addresses allow lookups of Yᵏ independent of the weights. Finally multiply by Xʲ and sum over all a. A group of eight identical digits stays at a root of R regardless of the challenges or t, so omit the entire group.

Addressing all eight cells after simultaneous reflection requires a 128 MiB distribution. Using only the left side needs just 4,096×9 elements but adds grouping by position. Compare costs including reordering on every pass, generating weights, skew in the sorted groups and final aggregation.

## Verification results

[F0274–F0280](../Akita/Moments.lean) prove the conversion to even degrees, weighted binomial expansion, summation by address and conditions for removing constant groups. Weights may be distinct extension field elements at each position. Each term must keep the same weight across t. Having each half constant separately is insufficient for omission. With 0 on the left and 3 on the right, t=2 gives an out-of-range value.

The [implementation](../../bench/akita-opening-chain/research/qwen-fold/response.rs) aggregates while reading both endpoints for numerical constraints in round three. Depth 2 uses direct evaluation. At depth 3 or more it aggregates all four D tables and 14 of 19 columns of [H](../../bench/akita-opening-chain/research/qwen-fold/mlp.rs). H retains column coefficients and per-tile challenges, checking the other five columns with their narrow ranges. At depth 7 both Japanese and English proofs matched previous proofs byte for byte.

The [GPU aggregation](../../bench/akita-opening-chain/research/qwen-fold/moments.metal) splits actual data into first and second halves, packing each group’s 12-bit right key and 20-bit position within its half into one word. For 2²¹ groups it uses at most 8 MiB of reordering space, about 64 KiB for frequencies and positions, 576 KiB for the power table and 1,152 KiB for the nine partitioned sums. Equality weights, reduction workspace and output are additional. Groups omitted because all values share a root numbered 303,213 for Japanese and 234,281 for English. Some remaining groups cannot combine their left and right numerical values, but all can be classified by the 4,096 left keys.

The first D table ran on an Apple M3 Pro. Each comparison is within the same trial. The first two rows give medians of 16 runs and the last two of seven, excluding one warm-up.

|Scope|Method|Japanese ms|English ms|
|---|---|---:|---:|
|Round 3|[Eight direct points](../../bench/akita-opening-chain/results/qwen3-fold/mom-jp.csv)|12.787|12.793|
|Round 3|[Including reordering](../../bench/akita-opening-chain/results/qwen3-fold/mom-en.csv)|5.789|5.888|
|Rounds 3–10, depth 7|[Eight direct points throughout](../../bench/akita-opening-chain/results/qwen3-fold/combined-jp.csv)|27.747|28.257|
|Rounds 3–10, depth 7|[Replace only round 3](../../bench/akita-opening-chain/results/qwen3-fold/combined-en.csv)|20.459|20.260|

Presorted input gave 4.176 and 4.325 ms for round three alone. Use the table values because sorting is required every time. Repeat trials for [Japanese](../../bench/akita-opening-chain/results/qwen3-fold/repeat-mom-jp.csv) and [English](../../bench/akita-opening-chain/results/qwen3-fold/repeat-mom-en.csv) gave 12.809 and 12.814 ms for eight direct points versus 6.040 and 6.447 ms including sorting. Combining rounds 3–10 at depth 4 took 19.537 and 19.621 ms, faster than depth 7 but requiring more [table storage](I0096-residency.md). We checked samples against the prover and also checked the final 16,384 elements at each depth. Timings exclude full H arithmetic, challenge generation and opening. See [I0104](I0104-prior-work.md) for comparison with existing round aggregation.
