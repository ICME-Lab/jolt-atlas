---
id: I0071
from: [I0020, I0025, I0037, I0038, I0052, I0065, I0069, I0070, F0053, F0110, F0118]
keywords: [4-bit encoding, Newton interpolation, bivariate polynomials, range checks, sumcheck, Akita, 4-bit LUT]
---

# Can 2 short coefficients encode a 4-bit key and check both range and arbitrary reads at once?

In an LLM proof we want to read an integer value, a forbidden-key indicator, and an arbitrary public table from the same 4-bit digit. Keep the coefficients passed to Akita small and preserve linear expressions for simple numeric reads. Over a general field a linear map from two variables to one has a nontrivial kernel. Restricting the permitted codewords makes the following map bijective.

```
d = 8 + 2x + 3y
d     0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
x    -1 -2  0 -1 -2  0 -1  1  0 -1  1  0  2  1  0  2
y    -2 -1 -2 -1  0 -1  0 -1  0  1  0  1  0  1  2  1
```

The [Lean proof](../Akita/PairGrid.lean) verifies that each coefficient has absolute value at most 2 and the sum of squares is at most 5. It also shows that over a field of characteristic greater than 144, all 4 expressions below vanish exactly on the 16 points above. This latter assertion allows a malicious prover to choose arbitrary field elements.

```
C₁ = x(x²−1)(x²−4)        C₂ = y(y²−1)(y²−4)
C₃ = x(x²−1)y(2y−x)        C₄ = y(y²−1)x(4x−y+2)
```

For example, (2,−1) and (−1,1) both read as 9. Only the former fails C₃. We must link both range and numeric claims. Use (0,0) for padding and read the number as 8 live + 2x + 3y, where live is a public indicator of row validity.

## Minimum degree for reading an arbitrary 16-entry table

Ordering x as 0, −1, 1, −2, 2 gives column lengths 5, 4, 3, 2, 2. Within each column sort by increasing y. For point (xᵢ,yᵢⱼ), take the Newton basis element to be the product of (X−xₖ) for earlier columns times the product of (Y−yᵢₗ) for earlier points in the same column. It vanishes on preceding points and is nonzero on the diagonal, so forward substitution interpolates any table. Each term has at most 5 factors. This includes forbidden-key indicators.

A bivariate polynomial of total degree at most 4 over a finite field has only 15 coefficients. Degree 5 is therefore minimal for arbitrary 16-entry tables with a fixed encoding and one scalar polynomial. This does not apply when changing the encoding per table, sending auxiliary variables, or restricting functions to numeric reads. A rectangular 4×4 layout requires degree 3 in each variable and total degree 6 for arbitrary tables. For numbers alone a range check using a quartic product on each axis suffices.

## Sumcheck over rows

First fix the table, order, widths, functions, and claims. For row i let Lᵢ be its numeric coefficient and fᵢ its function after mixing reads. Set fᵢ to 0 on unused rows. The forbidden-key indicator Hᵢ equals 1 for d ≥ 2ᵇ on active rows of width b and for d ≠ 8 on unused rows. Use the basis above for Hᵢ and fᵢ. After mixing reads, draw the row point τ and independent coefficients β₁,…,β₅. Subtract the public constant 8 Σ Lᵢ liveᵢ from the target and prove the following sum.

```
Σᵢ [Lᵢ (2Xᵢ+3Yᵢ) + fᵢ(Xᵢ,Yᵢ)
    + eq(τ,i) (β₅ Hᵢ(Xᵢ,Yᵢ) + Σⱼ₌₁⁴ βⱼ Cⱼ(Xᵢ,Yᵢ))]
```

For the public coefficient of each basis element, multiply first on Boolean rows and then extend the coefficient column multilinearly. Substitute the extensions of X and Y into each polynomial. Each row variable has degree at most 6. For n row bits, reconstruct 1 value per round and send 6n field elements. Send X(r),Y(r) at the endpoint r and check the equation before choosing a fresh t. With physical order (x₀,y₀,x₁,y₁,…), evaluation at (t,r) with t as the lowest bit gives (1−t)X(r)+tY(r). A single Akita opening at this point of the same table can check both.

Assume a correct opening. At most 1 value of t cancels a discrepancy in terminal values. If at least one row has a violation, even after fixing all mixing coefficients except the corresponding β, its coefficient is a nonzero polynomial in τ. By [I0070](I0070-mixed-rows.md), cancellation during mixing has probability at most (n+1)/q. Adding 1/q for initial read mixing, 6n/q for ordinary sumcheck, and 1/q for the final point gives an interactive local bound of (7n+3)/q per table. Here q counts choices for independent draws from the same set. We still require PCS binding to the same multilinear table at arbitrary check points, Fiat–Shamir analysis, and system-wide soundness including other tables.

## Search and counterexamples

- The [search](../../bench/akita-opening-chain/results/qwen3-pair-search.csv) used d = b + a x + c y, 0 ≤ b ≤ 15, 1 ≤ a ≤ c ≤ 8, coprime a,c, and x,y from −2 to 2. Among all 746 ways of choosing 1 point per d, 666 gave rank 16 for the evaluation matrix of total degree at most 5 modulo 2⁶⁴−59, rising to rank 17 when adding any of the remaining 9 points individually. The characteristic-independent proof covers only the example chosen above. CSV fields a,b,bias correspond respectively to a,c,b in the formula.
- For 16 uniform keys there are 22 nonzero entries in total and 7 of magnitude 2. Both counts are minimal because only 9 points lie on the axes and only 9 have both coordinates of magnitude at most 1. Weighting by the actual 2²⁶ digits of [I0066](I0066-merged.md) [changed the results](../../bench/akita-opening-chain/results/qwen3-pair-weight.csv). The proposal gave 97,852,683 nonzero entries and a sum of squares of 209,298,675. In the search, one encoding for 8+3x+4y minimized nonzero entries at 90,219,477, and one for 7+3x+4y minimized the sum of squares at 178,849,523. Summing x²+y² per point yields a different optimum from counting nonzero entries in codewords. The number of packed additions is yet another metric.
- The [440 quadratic extension cases](../../bench/akita-opening-chain/results/qwen3-pair-ext2.csv) used the same field as I0070 and 128 rows, with widths cycling from 1 through 4 on 113 active rows. The 3 variants used numeric reads alone, additional lookups on active rows indexed by 3 modulo 16, and additional lookups on all active rows. Using Python's random.Random(62514741 + seed), we selected valid digits within their widths, then reduced 64-bit random values for each component in order of numeric weights, 16-entry tables, lookup weights for applicable rows, mixing coefficients, row point, points for each round, and final t. Message hashes concatenated each round's values at 0,2,3,4,5,6 and both terminal values in the format of I0070.
- The 24 valid cases agreed with direct opening in 7 rounds and 44 elements. Full checks detected all 376 alterations, with 256 detected at the row sum, 72 at the endpoint, and 48 at direct opening. All 40 cases that also changed the numeric target and omitted 1 required check passed. The 5 controls used (3,0), (2,−1), (1,−2), key 2 in a width-1 row, and key 0 in an unused row. These were algebraic checks using direct evaluation in place of a cryptographic PCS.
