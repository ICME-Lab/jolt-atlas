---
id: I0069
from: [I0006, I0020, I0025, I0028, I0052, I0065, I0068, F0103, F0104, F0105, F0106, F0107, F0108]
keywords: [range checks, arbitrary lookups, polynomial division, sumcheck, Akita, interpolation, 4-bit LUT]
---

# Can we prove a 4-bit range check and arbitrary reads with just two intermediate values?

The 16-value range check in [Akita §6.1](https://opencryptology.org/2026/1983/text) pairs x with −x−1 using s = x(x+1) and splits 8 roots into groups of 4. Apply this structure to the original LLM digits. The goal is to keep each integer digit in 1 coefficient while checking arbitrary 16-entry lookups with this tree. This construction is a research proposal. It is not an existing feature of the public PCS.

## Combining the range and read in one equation

Let x = d − 8 be the witness for a 4-bit key d and set αⱼ = j(j+1). Let A be the product of the factors (s−αⱼ) for j = 0,1,2,3 and B the product of the remaining 4. Then A(s)B(s) vanishes exactly when x is one of the integers from −8 through 7. Measure degrees in s.

Consider any table f to check in a given row. The values at the two keys sharing s = αⱼ determine polynomials a, b of degree at most 7 satisfying the following equations. Assume characteristic at least 16.

```
a(αⱼ) = ((j+1) f(8+j) + j f(7−j)) / (2j+1)
b(αⱼ) = (f(8+j) − f(7−j)) / (2j+1)
f(d)  = a(s) + x b(s)
```

Divide a and b separately by A. Let R be the pair of remainders and Q the pair of quotients, with components R₀, R₁ and Q₀, Q₁. Write R(s,x) = R₀(s) + x R₁(s) and similarly for Q. Each component has degree at most 3. The following holds for arbitrary x.

```
R(s,x) + A(s) (W B(s) + Q(s,x))
    = a(s) + x b(s) + W A(s) B(s)
```

Thus valid x yields f(d) for every W. For invalid x, changing W always changes the result. The [Lean proof](../Akita/HalfTree.lean) establishes this property for any 4 versus 4 split of the 8 pairs. This avoids the 7 higher coefficients and their aggregation, auxiliary randomness, and inverse row weights required by the [proposal introducing an auxiliary variable into the product](I0068-digit-tree.md).

If the original table is a linear combination of a few shared tables with equality weights, interpolation and division by a fixed polynomial are also linear. Transform each table type into R and Q and apply the row coefficients later. If each row has an independently supplied table, the verifier may be unable to afford scanning every entry.

## Three stages of checks

Fix the public layout, ranges, functions, and read claims, and commit only x with Akita. For affine numeric reads, move the constants and retain a separate claim Σᵢ Lᵢ xᵢ = M until the end. Once x is known we can compute A, B, Z, R, Q, s as needed. Use no separate PCS for them.

1. Draw fresh randomness for Wᵢ = β eq(τ,i) in each row and form Z = W B + Q. The prover sends ΣR and ΣAZ. Check their total against the mixed lookup target. Verify the sum of products by quadratic sumcheck and request the two evaluations of A and Z at the same row point r.
2. After fixing the previous values, draw u and v independently and check Σᵢ [Rᵢ + eq(r,i)(u Aᵢ + v Zᵢ)]. Combining public coefficients first at each Boolean row gives terms of the form C₀ + … + C₄ s⁴ + x(D₀ + … + D₃ s³). Extending Cₖ, Dₖ, s, and x separately and multilinearly gives degree at most 5 per variable. Finally request s and x at the same point r′.
3. We cannot simply compute the evaluation of s from that of x. Use fresh randomness c, e to check Σᵢ [Lᵢ xᵢ + eq(r′,i)(c xᵢ + e xᵢ(xᵢ+1))] against M and the two claims. After cubic sumcheck, the sole remaining request is a single-point opening of x.

The first-stage product multiplies the multilinear extensions of A and Z. When forming public coefficients for Q and W B in the second stage, compute products on the Boolean cube first. Changing this order changes what we check. See [row mixing](I0070-mixed-rows.md) for the order of random draws and error probabilities.

### Narrow high digits and padding

For width b = 1,2,3 take x = d − 2^(b−1). Zero the A and Z columns in stage 1. In stage 2 add to R the product of W and the factors for the first 2^(b−1) roots. Arbitrary reads interpolate over this many points, so no quotient is necessary and the remainder degree is at most 3. On unused rows set A and Z to 0 and R to W x. All rows can use the same stage 3.

### Normalizing the 2 columns

When dividing A and B by constants a₀, b₀, multiply Q by a₀. The coefficient of W A B changes by a fixed nonzero factor. For consecutive groups of 4 with a₀ = 40,320, b₀ = 5,760, valid rows have the following values.

| j | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A / 40,320 | 0 | 0 | 0 | 0 | 1 | 9 | 45 | 165 |
| B / 5,760 | 245 | 189 | 105 | 33 | 0 | 0 | 0 | 0 |

Both fit in 1 byte, and A+B distinguishes the 8 pairs. This property applies when reading the original integer table to form the first sum. It does not imply that randomly folded values or Z containing W and Q fit in 1 byte. Interpolating A and B for 2 consecutive rows at the same t gives product t(1−t)(A₀ B₁ + A₁ B₀). With W in Z, each term of B carries its row's W, and lookup rows also retain the contribution of Q.
