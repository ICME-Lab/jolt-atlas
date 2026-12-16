---
id: I0393
from: [I0001, I0149, I0170, I0197, I0242, I0266, I0382, I0392, F0692, F0694, F0946, F1605, O0132, E02767, E02770]
keywords: [Gated DeltaNet, reverse recurrence, adjoint, rank-one update, state elimination, initial state, value projection]
---

# Can one scalar per head and position replace the history of matrix states?

Consider the recurrent core shared by [the two Qwen targets](../observations/O0132-qwen-targets.md). Use the [gated delta rule](https://arxiv.org/abs/2412.06464) in an exact commutative ring with fixed inputs. The [zkRNN abstract](https://opencryptology.org/2026/073) describes recursive transition proofs. Here the first question is whether a transition witness is needed at all. Treat convolution, normalization, query scaling, gate generation, output normalization and output gating outside this identity.

## A column at a time

Write K for key dimension and V for value dimension. For time t from 0 to T−1 take a scalar decay aₜ and write gate bₜ per value head. For column j of the K by V matrix S write

    s′ = aₜ s + kₜ bₜ (vₜⱼ − aₜ ⟨kₜ,s⟩),
    Yₜⱼ = ⟨qₜ,s′⟩,      s = Sₜ[:,j],     s′ = Sₜ₊₁[:,j].

The query is evaluated after the update. Keep both boundaries. Fix λ on times and e on keys. Generate a reverse carry h and feedback θ by

    h_T = e,
    rₜ = λₜ qₜ + hₜ₊₁,
    θₜ = bₜ ⟨kₜ,rₜ⟩,
    hₜ = aₜ (rₜ − θₜ kₜ).

No division is required. A zero decay resets the effect of earlier states. F2656 gives the one-step pairing. F2657–F2658 show existence and uniqueness on the given horizon. Adding the pairings in F2659 gives

    Σₜ λₜ Yₜⱼ + ⟨e,S_T[:,j]⟩ = ⟨h₀,S₀[:,j]⟩ + Σₜ θₜ vₜⱼ.

The reverse computation is independent of v and j. It uses a K-vector carry and one scalar feedback at a time. A prover can compute every θ with O(TK) arithmetic. Apply the identity to a common late projection over j to get O(TV) additional work for the two value tables. Include O(KV) for arbitrary initial and final boundaries. A known zero initial state costs less.

## What has to be proved

A prover could offer θ after λ,e. It must show that θ satisfies the feedback equations against the original k,q,a,b. Given θ, h is just a reverse scan with scalar multipliers. Investigate checking a late read of this scan without committing its TK entries. A late field scalar table of T entries per head is already a distinct Akita obligation. In particular it cannot be counted as T short digits. Initial and final matrix bindings are required for cache reuse. Set e=0 only when the final state is outside the claim.

For an additive perturbation Eₜ to the written column, the missing one-step term is ⟨rₜ,Eₜ⟩. A rounded key read, update, decay or output read has to be located precisely. The formula gives no bitwise equivalence to a floating-point implementation. Two value heads sharing q,k need not share θ when their gates differ.

See [F2656–F2659](../Akita/DeltaAdjoint.lean) and [axiom inspection](../../bench/akita-opening-chain/results/delta-adjoint/axioms.log).
