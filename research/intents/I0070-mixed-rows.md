---
id: I0070
from: [I0005, I0009, I0013, I0029, I0030, I0067, I0069, F0099, F0108, F0112, F0113]
keywords: [range checks, row mixing, soundness error, sumcheck, quadratic extension, Akita]
---

# Where do we need fresh randomness when combining several local range checks?

In the [proposal with two intermediate values](I0069-half-tree.md), fix the original integer table and read claims and disclose the chosen functions and widths before mixing rows. Let d be the scalar obtained by subtracting the target from the actual read polynomial, and let eᵢ be each row's range violation. Choose a point τ for n row bits and an independent β, and check

```
d + β Σᵢ eq(τ,i) eᵢ = 0
```

Fixing β at 1 misses the error eᵢ = a in all rows and d = −a for every τ. For example, set x to 8 in every row and shift the read target by A(72)B(72). With independent β, if either d or e is nonzero, the check expression is a nonzero polynomial of total degree at most n+1. The [Lean proof](../Akita/RowCheck.lean) establishes this counterexample and bounds the probability that the polynomial vanishes by (n+1)/|S|. All coordinates and β are drawn independently from the same finite set S.

## Order of reduction to a single point

1. The verifier fixes the table shape, connections, and values of all claims. The prover fixes 1 digit table x. Choose fresh read mixing coefficients followed by fresh β and τ for each segment.
2. Send the sums of products and remainders per segment and check that the total across segments matches the target. Then perform each segment's sumchecks. Fix the evaluations of both factors in ΣAZ before choosing the stage 2 coefficients. Recheck the remainder in this second stage too.
3. Discard intermediate tables as each segment finishes stage 2. The read points for s and x may differ across segments. Once all points and values across segments are fixed, mix each with a separate coefficient. A single cubic sumcheck including the original numeric reads reduces everything to one point of the whole table.
4. Finally verify the evaluation of x with Akita. Omitting this lets results checked against another x be reused. If the table is split across several distinct Akita commitments, each still needs binding.

Let rⱼ be the point obtained in stage 2 of segment j and i a row in the segment. In the final stage, row (j,i) has coefficient eⱼ eq(rⱼ,i) on x² and Lⱼᵢ + (cⱼ+eⱼ) eq(rⱼ,i) on x. Share the already necessary check of s without an additional multipoint opening to combine segments.

### Counting local errors

Consider an interactive check with fixed original table and public functions. Draw independently from q challenge choices. Let there be k segments of n bits each and m bits overall. Assume the single-point PCS opening is correct.

- If the total is wrong or some range violation occurs, fix β and τ outside a segment containing a violation. The theorem above gives a bound of (n+1)/q. When the read total alone is wrong and no violations occur, this check always detects the discrepancy.
- Standard sumcheck bounds for stages 1 and 2 in one segment total (2n+5n)/q. Cancellation when mixing two claims and the remainder costs 1/q. A union bound gives k(7n+1)/q.
- Cancellation in the final mixing of fixed segment evaluations and numeric reads costs 1/q, and the last sumcheck costs 3m/q. Add the error from any initial mixing of multiple reads with independent coefficients.

This sum is a local estimate for the construction. Lean covers the first mixing step. It excludes Fiat–Shamir, Akita extraction and collisions, other LLM claims, and overall guarantees across all layers.

## Checks in an extension field

[All 736 cases](../../bench/akita-opening-chain/results/qwen3-half-tree-ext2.csv) used the quadratic extension with p = 2⁶⁴ − 59, u² = 2. We also verified by modular exponentiation that 2 is a nonsquare. We ran 1 and 4 segments with 128 rows, 113 active, cycling through widths 1–4. The 3 variants used numeric reads alone, arbitrary lookups on 1 row in every 16, and lookups on every active row. We generated 8 examples with Python's random.Random(9026187 + seed), reducing 64-bit random values modulo the prime for each component. This deterministic test sequence does not aim to implement the theorem's uniform distribution.

| Case | Count | Observation |
|---|---:|---|
| Valid | 48 | All matched direct evaluation of x at the end |
| Invalid changes with required checks | 656 | All discrepancies detected |
| Same range violation in all rows with β fixed at 1 | 16 | All false targets escaped detection |
| Binding of s omitted in final stage | 16 | All substitutions of s escaped detection |

Invalid changes included exceeding the upper bound, modifying high digits, padding, signs, read values, cancellation between products and remainders, stage values, and discrepancies in the final opening. The 656 cases include counterparts of the counterexamples with β and binding of s enabled. Hash inputs were each segment's two totals, the first 2 stages' messages and 2 terminal values each, then the final messages and single-point value. We concatenated the constant term and coefficient of u of each transmitted extension field element as little-endian 64-bit values. Each round recovered the value at point 1.

With 1 segment we used 21 rounds and 77 elements. With 4 segments we used 47 rounds and 186 elements. Both ended at 1 point. We used direct evaluation in place of implementing actual cryptographic opening and transcript binding.
