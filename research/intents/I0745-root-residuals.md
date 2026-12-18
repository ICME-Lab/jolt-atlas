---
id: I0745
from: [I0098, I0181, I0186, I0196, I0631, I0643, I0736, I0744, F1060, F1064, F1152, F1161, F1810, F4411, F5553, F5555, E05307]
keywords: [long input, causal attention, root quotient, chunk, equality weights, sumcheck, signed histogram]
---

# Can a slab test finish without transmitting any array of root pairs?

[I0181](I0181-chunked-residues.md) divides each slab numerator by its own denominator, then combines their errors. Interpolating a quotient of root pairs is expensive. Projecting the numerator and denominator arrays independently before checking the quotients loses the intended identity (F1061). Move the product inside the Boolean sum.

Fix all true keys and weights of every slab and bind every weighted histogram Cᵢₐ and the joint label total H before drawing a single guarded z. Each actual leaf is (w,z−k). Fill empty space with (0,1). The dictionary is fixed with actual key a, public label fₐ and reciprocal qₐ=1/(z−a). Require z outside the dictionary. Let Nᵢ,Dᵢ be the genuine unscaled paired tree roots and Lᵢ,Qᵢ the two reads of Cᵢ against f,q. Define

    eᵢ = Nᵢ − Dᵢ Qᵢ
    H = Σᵢ (Lᵢ + η eq(g,i) eᵢ).

Here i is a k-bit index. Sample g after z and η independently. One fixed false histogram suffices. Exclude all its poles at cost at most m = max(local sites + dictionary size). Off those poles, F1810 costs at most m−1. Poles on other slabs cannot cancel the residual at this index before the independent equality draw. No numerator or denominator inversions are needed. The extra k and one field units from g and η are separate unless the same priced query returns all of them. No early weight or PCS failure is included here.

## A single endpoint for both trees and the label

Use a cubic sumcheck over the k slab coordinates. At its final point t, send N(t),D(t). For the histogram prove just the following remaining dot product with C(t,·).

    final − η eq(g,t) N(t) = Σₐ C(t,a) (fₐ − η eq(g,t) D(t) qₐ)

The coefficient of q depends on the point t. The table was fixed before z. Open its eight signed limbs at t and one address point, with the public operands evaluated there by a separate small fraction proof or the existing column elimination. The compressed root pair starts an ordinary paired descent at t. The root projection challenge must follow both endpoint values. At a non-Boolean point D(t) can be zero even when every Dᵢ is nonzero. No division by D(t) occurs.

## Working memory and computation

For attention with 1152 heads across the layers, use 256 heads times a full 1024-square causal tile per slab, with diagonal reflection and extra diagonal rows. The 2¹⁷-key table adds two MiB of signed limbs per slab. A fixed upper bound of 2²⁸ occurrence leaves gives 22 work bits for 120 local bits even after paying for the additional pole set. A single constant guard can cover many slabs. Gate has different key support and a different layout. Account for empty high slabs and the dimensions of their signed tables.

Regenerating a slab without a barrier at every sumcheck round remains a separate problem. Keep upper levels common at a cut as in [I0186](I0186-cut-forest.md), then replay the bottom of each slab locally. Measure retained state, regenerated work and proof growth for the cut. First establish the shared high test with true residues. Do not treat an isolated proof kernel as a complete proof.
