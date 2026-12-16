---
id: I0394
from: [I0149, I0170, I0382, I0392, I0393, F0943, F0945, F0946, F0947, F2656, F2657, F2658, F2659, O0132, E02770, E02774]
keywords: [Gated DeltaNet, final cache, weighted outputs, value projection, conditional error, Freivalds, adaptive witness]
---

# Can one test cover all outputs and the final recurrent matrix?

Keep the exact [GDN recurrence](I0393-delta-adjoint.md) over a finite field F. Before drawing any masks, bind the inputs a,b,k,q,v, the initial state S₀ and the claimed stack Z of output rows followed by the rows of the final matrix. The true stack is determined by those inputs. There is no intermediate state in this binding requirement.

Draw u uniformly over the V value coordinates and p independently over the disjoint union of T time and K final key coordinates. Split p into λ and e. Use a valid reverse certificate h,θ. Check

    pᵀ Z u = ⟨h₀, S₀ u⟩ + Σₜ θₜ ⟨u,vₜ⟩.

[F2660–F2661](../Akita/DeltaProjection.lean) give this equality for the true stack. If Z differs, apply the [rank-one test from Q10](I0170-reciprocals.md) F0946 to its fixed discrepancy. F2662 gives at most 2/|F| acceptance in the exact experiment, even with a different valid h,θ at every pair of challenges. Reusing one vector on both sides can conceal an antisymmetric discrepancy. Neither a small coefficient alphabet nor a multilinear equality mask was used for this count.

## Remaining obligations

- Bind θ before checking the feedback equations. The carry h is uniquely determined by θ and the terminal e through hₜ=aₜ(hₜ₊₁+λₜqₜ−θₜkₜ). Reduce its late reads to the original inputs. A claimed equality without feedback validation does not have this error bound.
- An already committed state can serve as the next chunk's input. Dropping e when the final state matters leaves K·V entries unconstrained. The decoder's convolution history must be handled separately.
- The input and output relations are linear in the projected value coordinates, including the boundary contractions. The masks and θ are generally full field elements. Their formation, binding, reduction, any batching over heads, and the actual Akita openings all need separate accounting.
- If a per-position rounded output is linked through authenticated residues, check the projection of the recomposed quantity. A projection of rounded entries alone does not establish the unrounded relation.

See [F2660–F2662](../Akita/DeltaProjection.lean) and [axiom inspection](../../bench/akita-opening-chain/results/delta-projection/axioms.log).
