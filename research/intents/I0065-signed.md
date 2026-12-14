---
id: I0065
from: [I0019, I0020, I0024, I0052, I0060, I0062, F0069, F0079]
keywords: [signed monomials, 4-bit digits, lookup addresses, ternary constraints, subring layout, LUT]
---

# Can signed Akita monomials represent 4-bit LLM digits?

Represent each rounding residual digit or lookup address d by a row Y with exactly 1 of 8 entries equal to ±1 and the rest zero. For position j from 0 to 7, set Yⱼ = 1 for d = 8 + j and Yⱼ = −1 for d = 7 − j. For instance, d values 0, 7, 8, 15 can be distinguished using only a change of sign at the same position 7 or 0 for each pair. Set all unused rows to zero.

The [proof](../Akita/Signed.lean) verifies the following properties.

- The 16 keys correspond bijectively to position and sign pairs. The nonzero count stays unchanged and the stored coefficient fits in 1 Akita radix-8 digit.
- On active rows, 2d = 15 + Σⱼ (2j+1)Yⱼ. Including padding gives constant term 15 × live. To reconstruct addresses, weight and sum this same linear expression across digits.
- The following identity holds for any 16-entry table f. For digits narrower than 4 bits, use f equal to 1 on forbidden keys. The right-hand side is 0 on unused rows. In odd characteristic we can divide by 2.

```
2 f(d) = Σⱼ ((f(8+j) − f(7−j)) Yⱼ + (f(8+j) + f(7−j)) Yⱼ²)
```

## Constraining the valid input set

Over a field of characteristic greater than 8 with public live ∈ {0,1}, either of the following systems imposed on all rows characterizes exactly the valid rows.

1. Require Yⱼ³ = Yⱼ at each position and Σⱼ Yⱼ² = live in each row.
2. Use the row sum T = Σⱼ Yⱼ and require Yⱼ² = T Yⱼ at each position and Σⱼ Yⱼ² = live in each row.

In the second system T² = live. If T is 0 then all entries vanish. If T is nonzero then each nonzero entry equals T. Always bind T to the row sum of the same table. We also need the existing claims tying the row to the correct address or operation result.

## Mapping to the subring

Change the [16-choice layout](I0062-selector-orbit.md) to 8 choices. Index the 128 groups per ring by 8g + u and use coefficient position 64g + 8j + u, with g from 0 to 15 and j and u from 0 to 7. This is bijective. At most 16 positions contribute to one output coefficient under U = X⁸. Their absolute values are at most 1. Addition can handle both the sign and the negacyclic reversal.

The [existing one-hot implementation](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-cpu-backend/src/sources/onehot/decompose_fold.rs) assumes consecutive positions and positive monomials. Commitments, responses, partial evaluations, and the opening point permutation must use the same new sign and position rules. The input nonzero count stays unchanged, and keeping the index format at 1 byte per digit saves no index storage. The savings come from the shorter expanded table and the resulting reduction in proving work.

Injectivity here concerns the encoding of 1 row. It makes no claim that all keys can be recovered after randomly mixing multiple rows.
