---
id: I0137
from: [I0001, I0088, I0094, I0095, I0096, I0101, I0102, I0104, I0115, I0117, I0118, I0126, I0128, I0135, F0274, F0280]
keywords: [rational interpolation, Toom–Cook, sumcheck, range polynomial, lookup table, third round, Metal, LUT]
---

# Can we still look up every range polynomial value using low-bit indices in the third round?

Combine [small evaluation points from Toom–Cook](https://flintlib.org/doc/algorithms/integers/multiplication.html) with [the sumcheck grid of Dao et al.](https://cs.nyu.edu/~zd2131/papers/26-speeding-ccs.pdf). Directly extending the 4-digit table in [I0126](I0126-square-charts.md) to 8 digits would need 8⁸ addresses per evaluation point type. We need values at 9 public points and can compute them indirectly.

## Two known challenges and internal points for this round

Let λᵢ be the 4 coefficients for the two known challenges, with Σλᵢ=1. Write the two adjacent groups of original digits as xᵢ,yᵢ ∈ [0,C], where C is one of 1,3,4,7. Choose integers a,b with d=a+b>0 and t=b/d. For each digit form

    eᵢ = a xᵢ + b yᵢ + C (max(0,−a) + max(0,−b))

Then 0≤eᵢ≤C(|a|+|b|). Subtract the same shift from Σλᵢ eᵢ and divide by d in the field to recover the field value at this point. Use the eᵢ as the address of a 4-digit mixture and store the corresponding value and its range polynomial evaluation. Apply layer coefficients and tags after the shared lookup because they differ across parts of H and D.

| (a,b) | t | Radix for C=7 | Points sharing a table |
|---|---|---:|---:|
| (1,0) and (0,1) | 0,1 | 8 | 2 |
| (1,1) | 1/2 | 15 | 1 |
| (2,1) and (1,2) | 1/3,2/3 | 22 | 2 |
| (2,−1) and (−1,2) | −1,2 | 22 | 2 |
| (3,1) and (1,3) | 1/4,3/4 | 29 | 2 |
| (3,−1) | −1/2 | 29 | 1 |

The last two rows need distinct tables despite the equal radix because their denominators and shifts differ. Only the first 7 finite points have |a|+|b|≤3. With this measure of integer coefficient size, identifying a general degree-9 polynomial at 10 finite points requires 4, which the choices above achieve. This gives no lower bound for other representations or methods using a known sum or leading coefficient.

## Planned comparison

For H evaluate the whole gate check at 10 points, sum all rows at each point and interpolate back to the original 9 points 0,2,…,9. For D only the range check before multiplication by the equality factor has degree at most 8. Use the 9 points above to recover the values needed by [I0101](I0101-range-cost.md). Leave numerical terms unchanged. Across 4 ranges the H tables hold 2,250,783 pairs of values and checks in 72,025,056 B. D holds only 1,230,514 check values in 19,688,224 B. Both computations follow the second challenge. Include construction cost and extra memory traffic relative to the original small address tables.

Compare against squaring and second-round tables for H and 25 moments for D. Keep the challenges, proof messages and verifier fixed. Count savings only where the new method beats the existing computation.

## Comparison after replacing the full computations

The [conditions covered in Lean](../Akita/RationalGrid.lean) include signs and shifts of coefficients, integer ranges, distinct fractions, interpolation and storage. The [GPU implementation](../../bench/akita-opening-chain/research/qwen-fold/rational.metal) and [conversion back to the original samples](../../bench/akita-opening-chain/research/qwen-fold/rational.rs) ran both computations for a total of 372 D tables and 114 H panels across three 1,024-position configurations. The results [matched every original sample](../../bench/akita-opening-chain/results/qwen3-fold/inner-checks.log).

The [36 separate runs](../../bench/akita-opening-chain/results/qwen3-fold/grid-times.csv) used an M3 Pro, 4 host threads, 1,024 positions and 1,001 predictions. Vocabulary processing used the pregenerated record from [I0134](I0134-decode-max.md). Each fresh process started with the request and record, ran inference and wrote the proof files. The table gives medians over 6 runs per path. Each path occupied each order position once, and each ordered pair of adjacent methods appeared once. Timings include building tables after the challenges became known. D3 and H3 are third-round numerical digit and gate processing. Overall proving time includes both and the digit commitment. A separate process verified only the public files on each run. Peak footprint is reported as both the median and maximum across the 6 runs.

| Inner commitment | Fraction tables | Digit commitment s | D3 s | H3 s | Proving s | Peak GB | Max GB | Verification s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original | None | 5.054 | 0.895 | 2.604 | 33.215 | 3.871 | 3.990 | 3.015 |
| metal | None | 1.811 | 0.897 | 2.631 | 29.835 | 3.876 | 3.916 | 3.000 |
| probe | None | 1.074 | 0.896 | 2.639 | 29.275 | 3.852 | 3.919 | 3.025 |
| probe | D | 1.044 | 0.754 | 2.660 | 29.155 | 3.888 | 3.940 | 3.015 |
| probe | H | 1.052 | 0.897 | 1.690 | 28.200 | 3.883 | 3.901 | 3.020 |
| probe | D and H | 1.072 | 0.758 | 1.694 | 28.365 | 3.853 | 3.922 | 3.000 |

The metal path moves only the I0135 computation to the GPU. The probe path adds early determination of extrema from I0136. All three remaining methods use probe. These timings exclude reruns dedicated to boundary comparisons. The control used the original proof with the same registration. The 3-bit tables, vocabulary checks and every output byte were identical.

Adding H beat probe in all 6 pairs, with a median paired saving of 1.20 seconds. D cut local third-round time by another 0.14 seconds or so, but adding D to H shortened total time in only 4 pairs. The median paired saving was 0.04 seconds, and one pair took 2.15 seconds longer. The directions of the overall D effect and the memory difference remain uncertain. Each method also incurred a separately measured 57.273 ms during ordinary generation to build the I0134 record. See [I0127](I0127-long-reply.md) for how hardware, models and claims compare with FlashProve.
