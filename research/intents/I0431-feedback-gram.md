---
id: I0431
from: [I0001, I0392, I0393, I0397, I0399, I0401, I0406, I0417, I0422, I0423, I0424, I0430, F2656, F2673, F2686, F2694, F2695, F2932, F2935, F2937, F2941, O0132, O0148, O0159, E03003, E03004]
keywords: [Gated DeltaNet, paired moments, Gram matrix, contraction, independent keys, feedback, window expiration, recurrent quantization]
---

# Can we evaluate the cost of expiration without sampling trajectories?

The [deterministic allowance](I0430-retention-energy.md) and simply dropping old coefficients favor different window lengths on [constant gate inputs](../observations/O0159-retention-energy.md). The latter misses changes in later feedback. Consider a third measure that includes those changes under a specified probability law. The [paired-world analysis of delta-rule memory](https://arxiv.org/html/2612.13272v1) studies the contraction from subsequent updates. Here the two memories have distinct clocks and only one loses old writes.

## Conditional moments

Condition on all earlier writes. Take independent fresh unit keys k in a fixed K-dimensional subspace with E kkᵀ=I/K there. Use independent centered scalar values with unit variance shared between trajectories. A uniform coordinate vector and a fair sign for the value suffice. A uniform sphere gives the same moments. The steps have known scalars and no innovation rounding. For x′=x+b k(v−⟨k,x⟩), y′=y+c k(u−⟨k,y⟩), with E vu=r and both value/key first moments zero,

    E ⟨x′,y′⟩ = (1−(b+c−bc)/K) ⟨x,y⟩ + bc r.

This follows by expanding the two updated vectors, using ‖k‖²=1 and E ⟨k,x⟩⟨k,y⟩=⟨x,y⟩/K. F2942–F2943 state the pointwise and finite-sum forms. For matched writes with the same gate b, put λ=1−(2b−b²)/K. When only the first vector receives a write the cross multiplier is μ=1−b/K (F2944). In particular 0≤λ≤μ≤1 for K≥1 and 0≤b≤1 (F2947). F2945 gives exact mean contraction of a difference for two matched writes.

## One Gram matrix suffices

Maintain E=L−Y and Y where L is the candidate live state and Y the full reference. Keep one vector per completed surviving exponent for contributions to L. Only expected inner products between these vectors are needed. Start all entries at zero.

1. At a jump form the previous exponent contribution as L minus all its earlier surviving groups at the previous clock. Subtract all newly expired contributions from E and remove them. If the jump exceeds W then E becomes −Y and no older group survives. All these operations are linear with known coefficients. Store the frozen groups at their completion clocks and rescale by the clock ratio where used. F2946 gives the pairing rule for a scaled subtraction.
2. With candidate and reference decays a and d, use A=aE+(a−d)Y and B=dY. The new states are E′=(I−bkkᵀ)A and Y′=(I−bkkᵀ)B+bkv. The live sum receives the same rank-one correction it would have received with a complete trace. Deleted writes never re-enter the live sum. Their effects on intervening innovations persist in the frozen groups.
3. Multiply the three pairings of A and B by λ, adding b² only for Y′ with itself. Multiply their pairings with each frozen vector by μ. Old mutual pairings remain unchanged in stored units. The conditional right sides are linear in the previous pairings, so the unconditional expected Gram matrix follows by induction. The calculation has O(W²) memory, O(W) work per write between jumps and O(W²) work at a jump. These are costs of analysis.

The resulting ratio √(E‖L−Y‖²/E‖Y‖²) uses expected energies. A new independent query with the same isotropic law gives the same ratio for the read. The [Lean results](../Akita/FeedbackGram.lean) and [axiom checks](../../bench/akita-opening-chain/results/feedback-gram/axioms.log) cover the local moment identities and linear operations. The dynamic history implementation and its statistical relevance require separate checks. Clock and gate histories can be supplied deterministically but their dependence on random keys and values could invalidate the conditional assumptions. Actual models may also revisit directions or remember particular targets.

The [clock comparison](../observations/O0185-band-energy.md) preserves the ranking by mean at each tested key dimension after adding a deterministic energy condition. Relative RMS under the bias-only law can change even when only the exponent representation changes. The [band argument](I0467-band-energy.md) avoids key independence at the expense of a small restriction on representable mantissas. It concerns energy of the actual writes, a separate property from the error against a reference.
