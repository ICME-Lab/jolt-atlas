---
id: I0725
from: [I0289, I0348, I0634, I0723, I0724, F2003, F2006, F2431, F2432, F5482, O0377, E05209]
keywords: [exact shortlist, coarse norm, joined error test, public cross term, tied projection, single quadratic product]
---

# Can two other statistics ride on an exact score check?

Consider the [tied screen](I0723-uniform-poles.md). Fix the gained final direction Y, coarse query Q, step s and listed scores before drawing score weights. Let P be the sum of the corresponding weighted embedding rows. Denote the claimed error sum by E and the query norm squared by N. The two integer lifts are still needed even if Q was chosen freely.

Adapt the [prefix factorization](I0724-prefix-product.md) and the [projected power rows](I0348-power-rows.md). For each active row draw a weight v, take b=u v with a separate common scalar u, and disclose just one aggregate C over the whole request. Then draw z and compare

    Σ (Y+zQ)(P+b(Y−(2s+z)Q))
    Σ listed_weight·raw + zC + Σ b(E−(s+z)² N).

C is the sum of P·Q. Grant the prover a free linear discrepancy even after seeing u. The degree-two discrepancy tests the projection of N. With N correct the constant coefficient probes E and the exact scores. Account for all preceding projections separately. At the product terminal the two factors are linear in Q, Y and the single tied projection P. Bind both with fresh tags. Preserve the ordinary screen on all vocabulary entries.

For comparison, a policy checking one versus twenty leaders changes how many edges contribute to P. A useful GPU implementation should read each listed embedding once over the full width and use the existing screening gaps to form C. Check the soundness and actual runtime, including padding and all first and last positions.
