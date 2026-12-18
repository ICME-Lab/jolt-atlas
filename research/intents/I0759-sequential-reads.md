---
id: I0759
from: [I0272, I0286, I0371, I0749, I0753, I0755, I0756, I0758, F1803, F1808, F1812, F5554, F5568, F5600, F5631, O0407, E05368, E05369, E05370]
keywords: [weighted lookup, diagonal coefficient, sequential table, repeated query, sparse attention, projected leaf, tile agreement]
---

# Can the second address check absorb the product over records?

For the rectangular scatter fix physical query chunks i, actual records j, a public owner i=o(j) and a tile equality test with coefficients τⱼ. The addresses are qᵢ and kⱼ. Let eᵢ and fᵢ be the current and predecessor labels. A linear combination hᵢ of those labels serves the dense product terminal. For all challenges available so far define total tables A,C,B,X,Hq of the query address and V,Y,Hk of the key address. Extend each outside its dictionary, for example by zero. The total extensions fix the honest targets even if an unrelated address is invalid. The dictionary entries still require authentication at their own points.

Take the joint target

    T = Σⱼ [ eᵢ(A(qᵢ)+B(qᵢ)V(kⱼ)) + fᵢ C(qᵢ)
             + hᵢ X(qᵢ)Y(kⱼ) + τⱼ(Hq(qᵢ)−Hk(kⱼ)) ].

This covers a rank-one value read, two row reads, the projected labels and tile agreement. The high tile weight for a factored dense point belongs on just one side. Independent coefficients for combining the original checks must be charged separately. Additional rank terms need additional columns.

## Query table first

Fix K = Σⱼ τⱼ Hk(kⱼ) before the query test. In the notation of [I0272](../Akita/ColumnLookup.lean) use five table columns (A,C,B,X,Hq). Their weights on a chunk are the sums, over its records, of

    (eᵢ, fᵢ, eᵢ V(kⱼ), hᵢ Y(kⱼ), τⱼ).

The message has degree at most 9 and coefficient 5 equal to T+K. Draw r after this polynomial. Bind the resulting weighted histogram on the query dictionary before its independent pole test. Its value check against the projected table also has to be proved. Suppose the fraction descent ends at a point with chunk weights θᵢ. The scalar transfer of F5568 leaves one address read and a weight read. The latter is

    Σᵢ θᵢ [1+mᵢ(r eᵢ+r² fᵢ)] + r⁵ Σⱼ θᵢ τⱼ + P
    P = Σⱼ θᵢ (r³ eᵢ V(kⱼ) + r⁴ hᵢ Y(kⱼ)),

where mᵢ counts the records of i. Include a prefactor from the scalar transfer outside the entire read, even when it vanishes. There is no division by that prefactor.

## Key table second

Fix P before a new η. Target P+ηK with a new diagonal polynomial of degree at most 5 and tracked coefficient 3. Use the columns (V,Y,Hk) and weights (θᵢ r³ eᵢ, θᵢ r⁴ hᵢ, η τⱼ). Draw σ and then fix a second weighted histogram before its own independent pole test. At the key leaf with weights φⱼ, the weight check is

    Σⱼ φⱼ [1+σ r³ θᵢ eᵢ+σ² r⁴ θᵢ hᵢ+σ³ η τⱼ].

The remaining inputs are linear address reads, public factors and linear reads of the fixed labels. The coefficients φⱼ θᵢ need a joint contraction on shared coordinates. Multiplying two separately interpolated values does not give this read.

## Limits

The owner map is public and total on the real records, including blocks of arbitrary multiplicity. Dummy slots require separate public masking. The two unit terms protect address membership under cancelling weights when the physical cardinalities are below the characteristic. Wrong P or K permits at most one exceptional η. Applying F1812 twice calls for two pole tests per table and the same late histogram for both of its tests. A single pole requires a different charge. A second terminal on a table requires a linear combination of the obligations fixed before the next independent challenge. Use the resulting sum of θ terms throughout, including the label contraction. One cannot silently reuse an adaptive histogram across independent column draws.

This removes a dedicated rank-product sumcheck over the expanded list in the algebra. It retains two lookup descents, adaptive binding of both small histograms, authentication of all their table products and the true address and cut reads. Compare their combined cost with direct scatter. No speed or end-to-end security conclusion follows from the identities.
