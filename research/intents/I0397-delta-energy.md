---
id: I0397
from: [I0184, I0267, I0392, I0393, I0396, O0132, E02782, E02783]
keywords: [Gated DeltaNet, rank-one update, scalar decay, cumulative rounding, energy, error bound]
---

# Can an integer policy preserve additive updates between two boundaries?

[Coordinate rounding](I0396-delta-rounding.md) can lose low rank in a single step. Consider a different integer function for the [shared Qwen recurrence](I0392-qwen-targets.md). Change the arithmetic only as an explicit candidate. A proof of this function would not imply equality with either released inference kernel.

## Store the decay separately

Let RN be nearest division with ties upward. Use positive integer scales B,L,G,J, a per-head scalar r starting at B and an integer state matrix M. Use units

    S = r M/(B L G),  k = K/L,  q = Q/L,  v = V/G,  β = b/J.

Every step uses a new scalar d between D and r with D positive. Compute a vector U and the next output in units of 1/G by

    U = RN(b (B L² V − d Kᵀ M)/(J d L²)),
    M′ = M + K Uᵀ,   r′ = d,
    Y = RN(d Qᵀ M′/(B L²)).

The effective decay is d/r. Rebase a continuing state as M₀ = RN(d M′/B) when a block ends and restore r=B. Rebase rounding costs at most 1/(2LG) per physical coordinate. A zero reference decay can start a fresh block with a zero incoming state. A positive step that would fall below D even after a rebase needs a separate rule, such as scaling the incoming matrix once at that boundary and using unit decay for the write. Boundary choice, gate calculation, query normalization and clipping must all be specified and proved. A head can need shorter blocks than its neighbor.

## Separate magnitude from approximation

Take one value column and write W(x,f)=x+k(f−β⟨k,x⟩). The physical update is W((d/r)x,βv+e) where |e|≤d/(2BG) and e=0 at b=0. For m=⟨k,x⟩ the balance is

    β(‖x‖²−‖W(x,f)‖²) + f² = β²m² + (1−β‖k‖²)(f−βm)².

When β≥0 and β‖k‖²≤1, charge any z≥0 with f²≤βz. The new squared norm grows by at most z. The charges add for a block with decays of magnitude at most one, including steps with zero gate and zero drive. This gives an honest range estimate. Dishonest, independently supplied coordinates need their own integer lift.

For a reference with decay α and the same k,β,v, put p₀=B and pₜ₊₁=αₜpₜ. If the internal integer starts at XB, rounds α times the preceding internal integer at each step, and rounds once more after division by X to emit rₜ, F2677 gives

    |rₜ−pₜ| ≤ δₜ = 1/2 + t/(2X).

When rₜ≥D>δₜ, put cₜ=rₜ/pₜ. Then |1−cₜ|≤δₜ/(D−δₜ). Use (d/r)cₜ=cₜ₊₁αₜ in F2676. The difference xₜ−cₜ x*ₜ follows the same write with drive β(1−cₜ₊₁)v+e. Charge its squared drive divided by β for positive β and zero for β=0. The distance to x*ₜ is at most the square root of initial squared error plus cumulative charges, with an additional |1−cₜ| ‖x*ₜ‖. The query adds its norm factor and output rounding. This calculation omits changes in upstream inputs, logits and later token choices. It does not measure quality or establish that a long block is available.

See [F2673–F2677](../Akita/DeltaEnergy.lean) and [axiom inspection](../../bench/akita-opening-chain/results/delta-energy/axioms.log).
