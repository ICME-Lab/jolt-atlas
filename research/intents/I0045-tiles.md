---
id: I0045
from: [I0008, I0013, I0022, I0041, I0044, F0018, F0024, F0025, F0028]
keywords: [TIE, row packing, column slices, padding, FlashProve, response count]
---

# Which layout limits padding and response count when applying TIE to every matrix?

Counting each M once in its owning segment gives 152 matrices in the [arrays from FlashProve's public example](../../bench/akita-opening-chain/results/flashprove-arrays.csv). There are 176 checks. In each segment, the length of ZZ equals 2 × 128 times the sum of the cell row counts of the matrices read there. The following comparison covers logical layouts of all M and ZZ tables. It excludes U3, BZ, weights, witnesses after digit decomposition, and recursion costs.

## Proposed layout

Take ring degree D = 2048 and subring dimension s = 64. Reverse the orientation of the [earlier proposal that retained columns](../../bench/akita-opening-chain/akita-retained-axis.md). Place 64 packed rows along the subring coefficient axis and columns in the remaining D/s = 32 positions. Each block spans 32 P columns. Split each ZZ by source matrix, giving 768 columns from 3 cells per row × 2 digits (high and low) × 128 combinations. Constrain unused final cells to zero and apply the offset only to valid cells.

Concatenate horizontally within each group sharing a row count, a segment where values become fixed, and a segment of last use. Handle M and ZZ separately. Across all paired column slices, assign the same random value to the same 64 rows. Give different groups of 64 rows distinct random draws and authenticate each column slice's response separately. Sum the corresponding column contributions in each check. This assumes the same column map applies to every row.

## Counts for the public example

The baseline sums 8,253,508,901 elements of M and 2,313,158,656 elements of ZZ. Count a slice of width k and height n as occupying 64 ⌈n/64⌉ × 32 P positions. The response count in the table is the number of column slices, and the block count sums ⌈n/64⌉ over slices. These counts differ from the number of commitments in one proof.

| Column partition | Responses | Blocks | Occupied positions in M and ZZ | Ratio to baseline |
|---|---:|---:|---:|---:|
| Per matrix, P = 128 | 380 | 103,908 | 27,238,858,752 | 2.578 |
| Horizontal concatenation, P = 128 | 264 | 64,236 | 16,839,081,984 | 1.594 |
| Horizontal concatenation, variable P | 264 | 64,236 | 11,843,983,360 | 1.121 |
| Horizontal concatenation, variable P | 305 | 78,258 | 11,093,137,408 | 1.050 |
| Horizontal concatenation, variable P | 575 | 142,277 | 10,598,017,024 | 1.003 |

The variable candidates reflect the [requirement that the number of block positions be a power of 2](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/opening-points-layout.md). For concatenated width k, round ⌈k/32⌉ up to a multiple of each of 1, 2, 4, …, 128 in turn. Take groups of 128 and use the binary expansion of the remainder to form column slices. Across all groups, retain the minimum occupancy for each response count. Actual shortness, compatibility with parameter tables, peak memory use, and speed remain unevaluated.

## Reuse and computation

- Wait 1 segment for qa and 2 segments for xbO. If we can isolate only the required parts, at most 42,293,856 elements of M and 33,554,432 elements of earlier ZZ tables must survive segment boundaries. Processing M a second time adds 507,526,272 logical input elements overall. The waiting strategy requires generating the M response after both ZZ tables become fixed. Revisit this order if another check needs the same response earlier.
- The column counts sum to 432,711 over all 176 checks. Applying 128 combinations to 64 rows for each response gives 3,544,768,512 terms. Computing the public coefficients first as in F0025 gives 55,387,008 terms for the coefficients and 27,693,504 terms for the M responses. Ternary additions and subtractions differ in cost from extension field products. We still need to construct the original ZZ, bind values, generate coefficients, and perform the verifier's computations.
- Is there a layout that justifies the extra responses while maintaining binding for each table and independent verification? In particular, investigate the cost of producing separate partial evaluations for each slice when splitting M by columns.
