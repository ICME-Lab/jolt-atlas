---
id: I0076
from: [I0048, I0049, I0060, I0075, F0036, F0038, F0070, F0145]
keywords: [Akita Fold, response scaling, two-fork extraction, kernel norm, public offset]
---

# How does halving the response change Akita’s two checks and extraction?

Let H denote the linear map combining the inner image and the projection to the opening target in the [Akita Fold relation](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/akita-fold.md). Assume the same ring acts on the input groups and check targets and that 2 is invertible. For each block, eᵢ denotes the pair of check targets and cᵢ the random challenge. Reconstruct z from three digits and add a fixed vector o with every coefficient equal to 36.

```
H(2(o+z)) = Σᵢ cᵢ eᵢ   ⇔   H(o+z) = Σᵢ cᵢ (eᵢ/2)
```

This preserves the original public image and passes only small digits to the next stage. The verifier must include the contribution of H(o). Precomputation may be impossible for the part that depends on the opening point.

## Conditions for extraction from two forks

[Lean](../Akita/Scaled.lean) shows that given two transcripts with the same e and challenges differing only at i, if the difference d is a unit, we can extract x satisfying d x = z−z′ and H(2x) = eᵢ. The public correction cancels. No assumption about the parity of an honest prover’s response is needed. Given two distinct extracted values 2x, 2y with the same original image, cancel the factor of 2 and clear denominators. If each denominator acts with norm at most 62 and the reconstructed values differ by at most 511, the nonzero kernel vector has norm at most 2 × 62 × 511 = 63,364.

This result is conditional on the specified linear map. Open issues include the outer matrix, which data can be fixed at the fork, agreement of values extracted from different projections, Fiat–Shamir, recursive stages, hiding and parameter reassessment. The current planner’s acceptance of ordinary signed coefficients does not establish that the check for halved responses is valid as is.
