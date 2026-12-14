---
id: I0067
from: [I0024, I0052, I0065, I0066, F0069, F0083, F0084, F0085]
keywords: [signed selectors, sumcheck, row sums, line interpolation, Akita opening, CUDA]
---

# Can we reduce signed selector checks to one Akita opening point?

The [current selector checks](../../bench/akita-opening-chain/src/segment/selector.rs) include claim mixing, row usage conditions, digit widths per key, and Booleanity. We want to preserve all these semantics when converting 4-bit keys to [signed rows](I0065-signed.md).

## Two reductions

Let Y be the table indexed by row r and position j. Choose mixing coefficients after fixing the table, order, live, digit widths, public functions, and all read claims. Combine the reads and forbidden-key masks into f. Require twice the claimed value for ordinary reads and 0 for forbidden masks. Give the forbidden masks random equality weights to prevent violations in different rows from canceling. Let W and V be equality weights for rows and positions respectively, constructed from independent points chosen by the verifier.

```
L(r,j) = f(r,8+j) − f(r,7−j)
Q(r,j) = f(r,8+j) + f(r,7−j) + γ W(r)
C(r,j) = β W(r) V(j)
```

Add γ Σᵣ W(r)live(r) to the target sum. Choose β, γ, and the mixing coefficients for forbidden masks and each read independently. Sum either of the following over the Boolean hypercube of rows and positions.

| Expression per cell | Degree per variable | Final requirement |
|---|---:|---|
| L Y + Q Y² + C (Y³−Y) | 4 | Y |
| L Y + Q Y² + C (Y²−T Y) | 3 | Y and T = Σⱼ Y |

Extend each input table multilinearly before multiplying. Away from Boolean points, squaring the evaluation of Y generally differs from multilinearly evaluating a table of squares. Preserve this distinction in sumcheck. In the second reduction T depends only on the row variables and is constant along the position axis.

## Binding the row sum

The [Lean proof](../Akita/LaneLine.lean) confirms that allowing a separate witness for the row sum lets a row with 4 entries of 1/2 and zeros elsewhere satisfy the local equations with a false T = 1/2. The correct T is 2.

Fix the final row point and let a be the 3-dimensional position evaluation point. Let P(t) be Y along the line from a to the point with every coordinate 1/2. Then P(0) is the ordinary opening value and 8P(1) the row sum. Since P has degree at most 3, the prover sends P(2), P(3) in addition to the ordinary value and T. After fixing these, the verifier chooses a fresh t and reduces the interpolated value to a single-point Akita opening of the same table. Permute the position axes to match the physical layout. If either endpoint is wrong, at most 3 values of t can agree with the correct opening.

This bound applies per table assuming a correct PCS opening. Account separately for all mixing, sumcheck and PCS errors, and noninteractive security after transformation.

## Additional costs

If each round sends as many field elements as the degree and recovers 1 remaining value from the sum, the original 17 tables take 17 × 29 × 3 = 1,479 elements. With 9 tables the quartic method takes 9 × 29 × 4 = 1,044 elements. The cubic method takes 9 × (29 × 3 + 3) = 810 elements, including T and 2 extra values on the line per table. All counts exclude ordinary opening values, each table's initial value, the transcript, and the PCS itself. The cubic method folds T and requires either rescanning indices or retaining extra values to aggregate the 8 position evaluations after the final row point becomes known.

The [current CUDA code](../../cuda/qwen/selector.cu) handles the first 4 variables by key histograms and reconstructs values from a small index table for the first 3 row rounds. With 2²⁵ rows and 16-byte extension field elements, workspace for 2 columns is (2²³ + 2²²) × 2 × 16 = 384 MiB. With 2²⁶ rows, writing all of Y, L, Q the same way takes 1,152 MiB, rising to 1,536 MiB with T. Even this increase alone exceeds the [ideal savings in I0066](I0066-merged.md).

Consider 2 possible remedies.

- Process the bit switching between the 2 tables immediately after the 3 position variables. Counting pairs of keys including padding gives at most 17² types. For identical pairs all Y and T values required by the first 4 rounds coincide. Summing only the weights of L, Q, C separately for each side allows the [formula for grouping equal values](../Akita/Sparse.lean). Performing these 4 rounds in place of the original 4 leaves 2²⁵ rows. Account for extra bins per segment and aggregation work.
- Numeric digit reads are affine, so move the constant part to the target. In this segment equality weights and digit width masks alone can generate Q. Place arbitrary lookups requiring separate coefficients in another segment. The quartic method can return to 2 columns Y and L for numeric segments alone. In the cubic method, adding T alone requires 576 MiB even at the same row count.

## Check records

The [finite field computations](../../bench/akita-opening-chain/results/qwen3-signed-check.csv) used p = 2⁶⁴ − 59, 128 rows × 8 positions, 113 active rows, and digit width equal to the row index modulo 4 plus 1. In 8 examples we mixed numeric reads, arbitrary 16-entry lookups, forbidden keys, and padding. Python's random.Random(7924103 + seed) supplied randomness. In each round we reconstructed one summand and interpolated, finally checking against direct evaluation from the physical layout. Hashes in the table use the concatenation of each round's values at 0, 2, …, degree and the terminal values in little-endian 64-bit format. For interrupted runs we used the sequence up to interruption.

- All 16 valid cases across the 2 methods passed. They used 30–36 pair types. Pair aggregation and independent dense table computation agreed at every sample point of the first 4 rounds.
- Across 144 cases involving changes to digit width, padding, signs, multiple selections, magnitude, 4 halves, the final round, opening values, and additionally the line and T in the cubic method, the sum, terminal equation, or line check detected a discrepancy.
- In the control omitting the row sum check, a false witness using 4 halves passed all 8 times. This example helps identify faulty implementations.

These algebraic checks over the prime field used direct evaluation in place of Akita openings. GPU runtime and acceptance by an independent verifier remain unverified.
