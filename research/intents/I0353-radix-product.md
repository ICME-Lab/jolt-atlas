---
id: I0353
from: [I0001, I0107, I0167, I0216, I0256, I0266, I0322, I0350, I0351, I0352, F0310, F1468, F2285, F2444, F2453, F2456, E02625, E02626, E02628]
keywords: [radix histogram, multiplicities, range table, two independent trials, integer counts, Akita, low-bit codes]
---

# Does the radix product alone authenticate the exact histogram?

For each position i bind a key aᵢ and a field code cᵢ before the challenges. Require independently that every key of the table belongs to the desired dictionary, as is automatic for a public enumeration. Choose a public weight wᵢ>0, grid of d+1 distinct labels and the [interpolated digit](I0352-dummy-radix.md). Write D=Σ d wᵢ and N≤D for the actual occurrence count. Use two fresh independent pairs (z,Y) and the same early data in both tests.

    ∏ᵢ G(cᵢ,aᵢ)^wᵢ = Y^(D−N) ∏ₗ (z−kₗ).

## Exact criterion

[F2457–F2462](../Akita/RadixProduct.lean) prove equivalence of the formal equality to the following conditions.

1. Each cᵢ is a grid label vⱼᵢ.
2. The multiset containing wᵢ(d−jᵢ) copies of aᵢ at each position is exactly the submitted occurrence multiset.

For necessity, factor in the polynomial ring in Y over F[z]. Each active digit divides the nonzero monomial target and must be on the grid. Then specialize the formal identity to Y=1. Equality of the two remaining monic polynomials recovers the integer multiplicity of every key. For sufficiency the unused capacity is exactly D−N. A random test only at Y=1 would skip the first implication.

If either condition fails the probability of satisfying both true scalar identities is at most D²/q². This applies to any repeated table keys. Choosing radix powers at every distinct key gives ordinary positional count semantics. A noncanonical set of weights can also work if every required count is representable. Including a position with a private key does not prove that its key is legal.

## Tradeoff

The total degree for the two challenge variables still uses D, independently of the number of code positions. In the [earlier layout](I0256-binary-trace.md), replacing 32 binary levels by 16 quaternary levels or eight hexadecimal levels at 2¹⁷ keys leaves D=2¹⁷(2³²−1). A 16-bit source would occupy 8, 4 or 2 MiB respectively before padding. The degree of the leaf polynomial in the submitted digit changes from 1 to 3 or 15. The actual leaf proof cost, signed width, padding, transcript and the independent occurrence product must all be included when comparing layouts. No speed claim follows.
