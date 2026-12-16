---
id: I0388
from: [I0162, I0184, I0362, I0383, I0386, I0387, F0809, F0811, F2091, F2616, F2617, F2619, F2635, F2640, E02745, E02746, E02749, E02750]
keywords: [exact norm, signed lift, correlation, constant coefficient, public preprocessing, Akita Fold, Frobenius]
---

# Can a verifier check the honest norm without rereading the model?

The [mean energy](I0387-twist-energy.md) does not exclude a large honest response at a maliciously chosen nonce. A fixed weight model makes a deterministic check possible. Use the integer negacyclic lift R=ℤ[U]/(Uˢ+1). Here σ permutes the exponents by p with the appropriate wrap signs. It is the integer lift of the action on coefficients, and the operation on an integer polynomial is substitution U ↦ Uᵖ. Write x* for substitution U ↦ U⁻¹ and λ for the constant coefficient. The actions commute, λ is invariant and λ(x*y) with the star applied to x is the ordinary dot product. In particular the lift energy is exact before reducing modulo p.

## One table of relative shifts

Let u,v range over g weight row groups. Give each group d=D+1 channel chunks. At registration store

    H[u,v,l] = lag(Wᵥ, Wᵤ*)[l],      0 ≤ l ≤ 2D

using [the same lag operator](I0383-twisted-channels.md) as in the application. Set yᵤ=c aᵤ for the two successive challenges. For the correct response z the identity is

    ‖z‖₂² = Σᵤᵥ λ( σᴰ(yᵤ*) Σₗ σˡ(yᵥ) H[u,v,l] ).

Expand one response into its chunks. On the term with first chunk i, apply σ^(D−i) to the entire product inside λ. The first factor now has a constant twist D. The remaining expression is exactly the twisted reading of the other response. Apply F2617 and sum over row pairs. This recovers the quadratic form for all challenges. The simultaneous [Gram lower bound](I0362-quadratic-state.md) concerns independent responses, whereas these multipliers are related by prescribed permutations.

## When it helps

A full table uses g²(2d−1)S integer positions in place of the gSh original weights of channel width h. It is smaller exactly for g(2d−1)<h. Entries can require many more bits than weights. For a uniform weight cap B each coefficient is bounded by ShB² by counting the scalar products. The remaining evaluation, the construction and authentication of H and any independent use of W must be priced. Symmetry can remove one of the two orientations of an off-diagonal row pair when computing a squared norm.

With correct registered data, rejecting above N² certifies the lift norm bound on accepted branches, so the [large-reference exception](I0386-known-twist.md) can be empty. Use a norm compatible with the kernel argument, for example a ceiling of Euclidean length in the shortest coefficient lift. Round the bound accordingly. A public rejection step changes completeness and a retry budget changes the probability of a successful false claim. The check does not establish coordinate admission or authenticate H automatically.

See [F2641–F2645](../Akita/TwistCertificate.lean) and [axiom inspection](../../bench/akita-opening-chain/results/twist-certificate/axioms.log).
