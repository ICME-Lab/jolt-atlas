---
id: I0068
from: [I0019, I0020, I0024, I0052, I0060, I0065, I0067, F0081, F0082, F0083, F0099]
keywords: [Akita, 4-bit digits, range checks, product tree, linear coefficient, lookup, LUT, Shout]
---

# Can we store a 4-bit value directly in one Akita coefficient and extract lookup values from the range check?

[Akita §4.1, §6.1, Remark 10.24](https://opencryptology.org/2026/1983/text) distinguishes the form of the original table, digit checks scanning the next recursive witness, and guarantees usable in collision analysis. Declaring the original input small does not prove the ranges required by the LLM. Here we also use the pairing of x and −x−1 from §6.1 for inference ranges and lookups. Explicitly add checks on the original table and retain the recursive witness checks.

For public width b from 1 to 4, set n = 2^(b−1) and store key d in 1 coefficient as x = d − n. Let s = x(x+1), αⱼ = j(j+1). Allowed x values form pairs j and −j−1 for 0 ≤ j < n. Read the integer itself linearly as x + n. For narrower high digits, use shorter products of the same form. Keep the original combination formula for addresses spanning several digits.

## Using the linear coefficient of a product

The [Lean proof](../Akita/DigitTree.lean) considers a field of characteristic p ≥ 2n, nonzero row weight w, and an arbitrary function f on keys. With Dⱼ = Πₖ≠ⱼ (αⱼ−αₖ), every factor in the denominator is nonzero.

```
hⱼ(x) = ((x+j+1) f(n+j) + (j−x) f(n−1−j)) / (w (2j+1) Dⱼ)
P(t)  = w Πⱼ (s−αⱼ + t hⱼ(x))
```

The constant term vanishes exactly for admissible x. In that case only one factor vanishes at t = 0, so only the term selecting that factor contributes to the linear coefficient. The other factors give Dⱼ, canceling the denominator to recover exactly f(d). For padding, set the first factor to x and the rest to 1. Ordinary numeric reads can remain in a separate linear term, avoiding conversion to hⱼ.

## Reducing all rows to one opening

1. Fix x with Akita. After settling the row layout, widths, and claims, mix them with independent coefficients. Let w be the equality weight at a random row point, excluding 0 and 1 from each coordinate here. On Boolean rows we can generate the reciprocal of w by inverting the factors for each bit.
2. Add t times the numeric read to each row's P and sum. Set the constant term to 0 and the linear coefficient to the public mixed target. Choose t after the prover sends the 7 coefficients of degrees 2 through 8. If the actual constant or linear coefficient differs, at most 8 values of t can agree with the correct evaluation.
3. Separate the numeric read total and arrange the remaining product in a binary tree. At each level reduce the parent to the product of 2 children, send left and right values at the same row point, then mix them at a fresh evaluation point for 1 bit. With 8 leaves there are 3 levels. Compute products on the Boolean cube at each level and bind the multilinear evaluation of the resulting table in the next check.
4. The leaf claim is a sum of quadratics with public coefficients. Mix in the numeric read claim with a fresh coefficient and reduce to just 1 point of x by a final cubic sumcheck. Combine coefficients on the Boolean cube before extending them multilinearly. Computing inverse weights or products first at non-Boolean points changes the equation.

The count in step 2 assumes a discrepancy after aggregation. Account separately for cancellation between rows, cancellation due to mixing coefficients, other sumchecks, and Akita errors. Here we formalized the correct identities for each row, their aggregation, and the number of agreement points of univariate polynomials.

## Checks and limitations

The [computation record](../../bench/akita-opening-chain/results/qwen3-digit-tree.csv) used p = 2⁶⁴ − 59 with 113 of 128 rows active. Widths cycled from 1 to 4. We tested numeric reads alone, an arbitrary lookup added every 13 rows, and lookups added to every active row, using 8 variants of Python's random.Random(4728179 + seed). Each round sends samples at 0, 2, 3 and recovers the value at 1. The hash records the transmitted higher coefficients, separate numeric total, round samples, left and right values at each level, and final opening value concatenated in that order as little-endian 64-bit values. Numeric-only cases omit the first two.

All 24 valid cases agreed with direct computation at the final point. We detected discrepancies in 272 cases including out-of-range inputs, narrow digit violations, and changes to padding, keys, tree values, directions, normalization, higher coefficients, claims, final messages, and openings. In the control fixing t first, adjusting only the quadratic coefficient to fit a false target let all 16 cases pass. These checks replayed the algebra over a finite field without actual transcript or PCS verification.

This construction adds a scan for the higher coefficients, and checking the binary tree and leaves takes roughly 8 rows' worth of pair processing in total. Even with few arbitrary reads it may offer no advantage over the already sparse Shout. Next investigate eliminating the stage that sends higher coefficients while retaining [Akita's binary and four-way products](https://opencryptology.org/2026/1983/text).
