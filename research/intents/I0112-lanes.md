---
id: I0112
from: [I0001, I0062, I0063, I0072, I0077, I0098, I0100, I0104, I0105, I0111, F0079, F0125, F0127, F0356]
keywords: [negacyclic convolution, subring shifts, 16-bit accumulation, Q10 weights, Akita Fold, Metal]
---

# How narrow can the integers be when computing Akita responses with resident weights?

[Sharing columns at one point](I0111-columns.md) reduced the 36 registered columns to one inner digit each. Each column contains 8 blocks of 1024 ring elements. Let X²⁰⁴⁸=−1 and U=X¹⁶. Each block’s challenge places ±1 at 31 distinct positions in U. Akita handles sampling and retries.

## Starting point

- Retain [Akita’s challenge rules](https://layerzero-labs.github.io/akita/how/transcript.html) and the [pinned version’s distribution](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-challenges/src/config.rs). [Akita’s optimizations](https://layerzero-labs.github.io/akita/how/optimizations.html) use contiguous reads of [−a,a] for one-hot commitments. Signed shift-and-add methods and [small polynomial multiplication in Dilithium](https://arxiv.org/abs/2306.01989) are known. The local akita-cuda fold_response.cu also reuses digits loaded into shared memory per block.
- Compute this negacyclic product using the same array and ordering as the row reduction that reads Q10 weights. Constructing signed windows on the fly can also eliminate wraparound tests per product. Which method runs faster depends on the GPU.
- For output 16i+k every term preserves k. Distinct shifts never read the same source coefficient twice. Splitting each row of fixed registered weights into 16 residue classes thus bounds the sum of 31 absolute values before selecting the positions. Using only the global maximum gives 31×2048, exceeding signed 16-bit capacity.

## Decision criteria

Examine the conditions and cost of adding within each column in 16 bits and widening to 32 bits outside it. Verify the bound over every actual coordinate. Compare runtime and scratch space for the original 32-bit multiply-adds, signed windows and narrow additions with identical inputs and challenges. Require reproduction of the same response in the Fold of an actual proof and successful independent verification. Report the remaining overall work as well.

## Conditions

By [negacyclic product lemmas F0370–F0374](../Akita/Lanes.lean), the input appearing at 16i+k is 16((i−j) mod 128)+k. The sign flips due to X²⁰⁴⁸=−1 exactly when i<j. For a row A, place [−A,A,−A] in scratch space. Starting at 2048−16j for positive shifts and 4096−16j for negative shifts gives the required sign at every coordinate. Even the largest index fits within three rows.

For fixed row and k in each column, distinct pairs of block b and shift j read distinct coordinates. The longest accumulation across 8 blocks has 248 terms. Let x range over the 8×128 weights in this row and residue class. For c≥0 every partial sum satisfies

    |sum| ≤ 248 c + Σ max(|x|−c, 0)

Split each term into a part bounded by c and an excess, counting even unselected coordinates for the excess alone. [F0375–F0380](../Akita/Lanes.lean) cover any intermediate subset. Coefficients of ±2 or repeated shifts violate the assumptions. Before passing challenges to the GPU, check length, positions, duplicates, absolute values and digit settings. We do not rely on resampling.

[Akita’s existing narrow accumulator](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-cpu-backend/src/sources/poly_helpers/decompose_fold_partitioned.rs#L61-L111) partitions terms using the maximum absolute coefficient and the sum of absolute challenge values. We examine when the uneven distribution of fixed weights and the subring shifts allow continuous addition across all 8 blocks of one column.

## Checks on fixed Q10 weights

The [scan of all 36 columns](../../bench/akita-opening-chain/results/qwen3-fold/lanes.csv) zero-padded missing final rows and checked 36×1,024×16 cases. The maximum absolute value was 1,264. The sum of all absolute coefficients reached 40,008, exceeding 32,767 in 355 places across 18 columns. This indicates a loose bound, with no implication of actual overflow.

|Bound calculation|Maximum across all rows and residue classes|
|---|---:|
|Largest 31 magnitudes per block|23,641|
|c=32|26,850|
|c=48|26,752|
|c=64|28,597|
|c=80|31,404|
|c=96|34,511|

With c=48, update 1,024×16 counters of 32 bits while reading each column alongside existing row reduction checks. Reuse 64 KiB across columns. Reject the 16-bit path if the excess sum exceeds 20,863. The challenge distribution and verifier norm test remain unchanged. Add across the 36 columns in 32 bits. The absolute value is at most 1,179,612 on the narrow path and at most 18,284,544 even using only the original Q10 range.

## Comparison on actual openings

For the [measurements](../../bench/akita-opening-chain/results/qwen3-fold/weight-fold.csv) on an Apple M3 Pro, we warmed up each method once on the same 8,928 terms from one proof and ran all 6 permutations of the 3 methods. We timed GPU commands from start to finish. Each path processes the same weight buffer in 9 passes of 4 columns, updating one 8 MiB result. Signed windows increase storage per threadgroup from 4 KiB to 12 KiB. Timing excludes copying output to the host, kernel preparation, challenge generation and the rest of the proof.

|Method|Japanese median ms|English median ms|Median across 12 runs ms|
|---|---:|---:|---:|
|Choose sign per position and add in 32 bits|39.30|39.33|39.30|
|Add from signed windows in 32 bits|27.27|27.28|27.27|
|Add from signed windows in 16 bits within columns|22.55|22.53|22.53|

Windows and 16-bit arithmetic together gave about 1.74× speedup, with narrow addition alone contributing about 1.21×. The comparison covers three paths in one Metal implementation. For each request all outputs agreed and all 2,097,152 coefficients matched standard Akita responses. Proofs generated with GPU responses passed the ordinary verifier and matched standard proofs byte for byte.

Fold challenges remain unknown when row reduction finishes. Fold rereads 1,192,755,200 bytes of weights and adds 18,487,705,600 contributions including zeros. Coefficient count, proof length and number of weight scans remain unchanged. For proof time t ms per request, the fractional difference ignoring overlap with other work is about 16.77/t. This alone cannot determine the speedup for the full inference proof.
