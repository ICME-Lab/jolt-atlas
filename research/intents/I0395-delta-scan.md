---
id: I0395
from: [I0149, I0152, I0178, I0186, I0250, I0373, I0393, I0394, F0692, F0719, F0945, F2659, F2661, E02775, E02777]
keywords: [Gated DeltaNet, virtual carry, scalar scan, affine composition, product tree, GKR, sumcheck]
---

# Can the proof read the reverse carry without committing it?

After binding the [scalar feedback](I0393-delta-adjoint.md) θ, define h by the reverse recursion from e even when θ is wrong. The outstanding equation at each time is

    θₜ = bₜ ⟨kₜ, λₜqₜ + hₜ₊₁⟩.

Combine the T scalar discrepancies with fresh weights and reduce the right side by sumcheck over time and key. For a final point split between those axes, a read of hₜ₊₁ is a sum of wₜ ⟨r,hₜ₊₁⟩ with a common key vector r. Use the same r for all times in this read. Add any required multiple of ⟨r,h₀⟩. A different key vector for the initial state may require an additional instance or a joint reduction.

## Four field entries per interval

Put fₜ=λₜ⟨r,qₜ⟩−θₜ⟨r,kₜ⟩ and yₜ=⟨r,hₜ⟩. One reverse step maps the incoming yₜ₊₁ and accumulated answer z to

    (aₜ yₜ₊₁ + aₜ fₜ, z + wₜ yₜ₊₁).

Represent an interval by the map (x,z) ↦ (A x+B, z+C x+D). The empty interval is (1,0,0,0). A leaf is (aₜ,aₜfₜ,wₜ,0). Apply the right interval before the left. The four parent entries are

    A = Aₗ Aᵣ,       B = Aₗ Bᵣ + Bₗ,
    C = Cₗ Aᵣ + Cᵣ,  D = Cₗ Bᵣ + Dₗ + Dᵣ.

At the root use x=⟨r,e⟩ and z=0. F2663–F2666 establish the ordered splits and the two reads for arbitrary θ. A vanishing decay or identity padding does not require a special inverse. The vector h has no precommitted representation in this reduction.

## An opening schedule to test

Reduce an arbitrary scalar mixture of the four parent fields as in [the Q10 product trees](I0152-tree-endpoints.md). Within a gate the four quadratic terms are the outer product of (Aₗ,Cₗ) and (Aᵣ,Bᵣ). F2667 gives the line interpolation. With multilinear public weights the individual degree is at most three. At the terminal point request four values on each child. Bind these answers before mixing them with fresh coefficients into a sum over the next layer. Each new component mask is the product of the common equality weight on the old point and a linear weight on the extra child bit. Price the affine mixing loss, sumcheck rounds and original source openings separately.

The scalar tree has O(T) nodes. Forming its leaves still needs the O(TK) projection of q,k. At the leaf terminal a multilinear read of aₜfₜ is a read of a pointwise product and needs its own reduction. Only θ is proposed as an additional committed feedback table. It is a full-field vector drawn late. The original [stack test](I0394-delta-projection.md) and this calculation concern an exact algebraic core, with no claim of equivalence to a sequence of rounded matrix writes.

See [F2663–F2667](../Akita/DeltaScan.lean) and [axiom inspection](../../bench/akita-opening-chain/results/delta-scan/axioms.log).
