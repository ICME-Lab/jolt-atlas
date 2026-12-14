---
id: I0047
from: [I0013, I0031, I0046, F0001, F0003, F0018, F0030]
keywords: [column splitting, image intersection, partial sums, ternary coefficients, negacyclic multiplication]
---

# What information does ZZ leave undetermined when we split the columns?

For one row, let A and B map the left and right columns respectively to 128 combinations. Retain the sum A(x) + B(y) recovered from ZZ. What information must we store to obtain the left contribution once β is known? Compare preparing for every β before projection with supporting only a fixed β.

Where the images of A and B overlap, a change on one side can cancel a change on the other. Find the limits when inputs range over the whole space and isolate the effects of the actual ternary coefficients and integer constraints. Also compare temporarily storing one side's contraction while generating ZZ.

## Results and comparison

The [splitting lemmas](../Akita/Split.lean) show that the possible changes to the left side that preserve the sum form exactly the intersection of the images of A and B. If a fixed projection L annihilates this intersection, the sum alone suffices for the computation. The number of cases that additional information must distinguish equals the cardinality of the image of this intersection under L. To prepare for arbitrary projections, take the identity map. This result assumes both inputs can vary freely. Actual quantization constraints or other retained information may change it.

For the [public example](../../bench/akita-opening-chain/results/flashprove-arrays.csv), we counted each M matrix separately, rounding up the last column slice's width to a power of 2 divisible by 32. Each block contains 64 rows.

| Maximum width of M | Column slices of M | Occupied elements of M | Matrices split in 2 |
|---:|---:|---:|---:|
| 4,096 | 204 | 9,077,905,408 | 52 |
| 8,192 | 152 | 10,960,623,616 | 0 |

At width 4,096, splitting is necessary for 36 af, 12 as, and 4 hf matrices. When computing ZZ, process the smaller side first and temporarily store only the 128 partial sums for each packed row. Once β is known, derive one side from those sums and the other from the difference with ZZ. Check both column slices and ZZ. Store the partial sums as prime field values, without assuming that each alone fits the digit range of ZZ.

In this case, rereading the smaller side after β would involve 2,366,183,952 elements across all segments. The partial sums total 145,406,976 elements, with at most 11,185,152 in any segment. We still need to prepare the original digits for response generation. Speed including digit conversion and new writes remains unmeasured.

## Conditions for numerical checks

- The modulus was 2⁶⁴ − 59. Using units of 64 packed rows from 65,536 cell rows, we synthesized just 2 blocks, the first and last. The last block had 64 valid cell rows. We ran 400 and 1,536 columns twice each with different Θ, and 4,816, 5,990, and 7,200 columns once each. Cells held integers from −4 to 4. Ternary coefficients followed the proportions in [R6.7](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/FORMAT.md#L530-L534). Sparse challenges used [Akita's rank representation](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/transcript.md#sparse-fold-challenges), with 31 of the 64 coefficients of absolute value 1 and 10 of absolute value 2. The projection used 2 prime field components.
- We checked row combinations at 172,032 coordinates across 7 cases. Responses using matching random draws and responses using separate draws with partial sum checks both agreed with direct computation. In each trial we separately changed one digit, one element of the M response, the randomness on just one side, and the final offset. All 28 changes caused mismatches. We checked negacyclic products using both signed shifts and matrices.
- In all 10 column slices, the square submatrix corresponding to the first 128 columns of Θ was invertible over the prime field. In this sample each side spans all 128 dimensions. These checks yield neither a lower bound for range-restricted inputs nor a cryptographic false acceptance probability.
