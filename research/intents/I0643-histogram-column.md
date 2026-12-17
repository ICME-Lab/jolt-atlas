---
id: I0643
from: [I0001, I0172, I0575, I0631, I0638, I0640, I0641, I0642, O0340, O0347, F0949, F3853, F4295, F4355, F4389, F4391, F4393, F4397, F4398, F4399, F4407, F4408, E04612, E04613, E04614]
keywords: [histogram terminal, rational column, deferred sumcheck, normalized weights, zero coordinate, Gate alphabet, verifier time, trace discharge]
---

# Can the commitment itself select the public column projection?

The [joined equation](I0641-joined-column.md) tags a vector of claimed public operands B. But no earlier phase requires B. Only the dot product with the true histogram read A is needed. The signed limb values of this read are already required for the Akita opening. Assume the commitment gives one fixed histogram and the opening is correct. Treat any failure of these assumptions separately. In particular the author cannot choose the projection after observing other evidence.

## Omit both endpoint vectors

Draw η after binding the late histogram, its label total V and both poles and mixture. Use the existing 18 quadratic rounds at V, carrying ηK implicitly. The operand is the sum of labels and η times the mixed rational column. Denote its components at the final point r by L and ηR respectively. Send only the eight signed limb evaluations per histogram block. Recover A with the ordinary centering, powers and extension marker. Write G for the last uncorrected claim and θ for the product of all r coordinates.

    A·L − G = η (θ K − A·R)

Append dictionary sites to the occurrence tree. If θ is nonzero keep all original weights and set u=θ. At zero set all original weights to zero and u=1. The new sites have weights −Aᵢ eq(r,j)/u. A single inversion suffices and the denominator is always nonzero. Keep all keys unchanged even at zero weight. If S is the sum of the mixed fractional roots of this forest then the last equation becomes A·L − G = ηuS. The left-hand signed private label part is linear in the early trace.

## Transfer the entire check

Fix the fraction roots and terminal assertions before drawing an independent challenge ρ to incorporate the last equation into the previous trace residual. Use independent terminal keys, weights and discharge challenges as before. Neither η nor the earlier tags can do the work of ρ. Use one common Akita read of the histogram, the same model and early trace commitments and the same integer function. Keep the rejection of every zero denominator product.

[The exterior layout](I0642-exterior.md) has 26 blocks. Measure the additional 8 signed reads against the old 50 operand fields removed plus the early plane cost. Compare direct with joined reading at a matching histogram when feasible. Check whether the direct support can remain available for short inputs and exceptional tails. Include the full mixed-tree sum, new tag order, peak memory, CPU verification, H100 author time and cumulative storage in the decision.
