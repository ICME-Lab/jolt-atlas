---
id: I0387
from: [I0050, I0162, I0231, I0296, I0299, I0318, I0383, I0386, F0047, F0809, F0811, F2067, F2070, F2085, F2265, F2617, F2635, E02745, E02746, E02748]
keywords: [second moment, Frobenius conjugates, signed shifts, orthogonality, negacyclic transform, response norm, honest completeness]
---

# Does sharing the signs between conjugates cost a factor of d in the mean energy?

Consider the [twisted response](I0383-twisted-channels.md) before modular reduction. Work with integer source coefficients and signed permutations lifting U ↦ Uᵖ in the power-of-two negacyclic ring of width S. For the norm calculation use real coefficients and evaluation at the S complex roots of Uˢ+1. A finite-field transform alone gives no real norm bound.

## Cancellation

For a uniform support of size k with independent signs the coefficient covariance of c is (k/S) times the identity. Different positions have mean product zero conditional on their support. Each position is occupied with probability k/S. More generally the paired sum over a finite tape may be any scalar multiple q of the identity before dividing by the tape size.

At a root ζ, the response for one remaining feature is

    z(ζ) = Σᵢ c(ζ^(p^i)) Wᵢ(ζ^(p^i)).

The roots ζ^(p^i) are distinct when i ranges over fewer than or exactly the order of p modulo 2S, namely S/2 for S≥4 and p≡5 mod 8 by [the order calculation](I0296-orbit-projection.md). Take two different such roots. Their ratio is a nontrivial S-th root of unity. Its first S powers sum to zero. Thus the mixed second moment of the two evaluations of c, with one at the inverse root, vanishes. On the diagonal the mean is k.

Sum over the odd roots. For each i, exponentiation by pⁱ permutes this set. Applying the same orthogonality to the geometric progression of roots gives Parseval's identity. The inverse-root evaluation is the conjugate for real source digits. Summing the features gives

    E ‖z‖₂² = k Σᵢ ‖Wᵢ‖₂².

For an independent earlier row sum with independent signed shifts and support size h per row symbol, another factor h multiplies the energy of all original weights. If the two symbol draws are correlated this step needs to be repeated. The average does not acquire an additional multiplier counting chunks. The shorter response can still have a much larger typical individual coefficient.

## Limit

This calculation assumes isotropic second moments and distinct twisted frequencies. Selecting only a prefix of the possible supports can break isotropy. Selecting a nonce changes the distribution. A mean can give a lower bound on honest energy admission by Markov, as in the [Akita planner](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-planner/src/response_model.rs#L32-L41). It does not imply that every coefficient fits its digit allotment or that an arbitrary branch supplies a short honest reference for [F2635](../Akita/KnownTwist.lean).

[F2636–F2640](../Akita/TwistEnergy.lean) check the paired sums, geometric cancellation and resulting spectral identity given the covariance, distinctness and basis relations. The specialization to the real norm and the signed-support distribution is the argument above. See [axiom inspection](../../bench/akita-opening-chain/results/twist-energy/axioms.log).
