---
id: I0197
from: [I0001, I0148, I0149, I0150, I0166, I0169, I0174, I0180, I0182, I0186, I0193, I0196, F0690, F0691, F0692, F0703, F0859, F0872, F0968, F0974, F1039, F1216, O0030, O0038, O0044, O0050]
keywords: [causal attention, shared time weights, grouped-query attention, row mass, adjoint read, maximum gather, tail restoration, rank one, slack planes, verifier memory]
---

# Can the verifier collapse the time axis once per layer before using the head weights?

[FlashProve §11.3](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md) combines linear reads, the maximum and both rounding checks. [Twist](https://people.cs.georgetown.edu/jthaler/TwistShout.pdf#page=87) already evaluates an ordered relation on equality weights. [The earlier transpose](I0149-causal-reads.md) exploits the two mirrored triangular regions. [The selected-key proof](I0166-selected-keys.md) moves the head-dependent scatter to a separate sumcheck. [The terminal reader](I0174-terminal-weights.md) shares vectors that are identical. It still constructs and projects 16 scaled copies of most time weights. Can we use the common factors even when the copies differ?

## Two planes in one aligned call

Planes 144–159 and 160–175 of [the packed forest](I0169-packed-forest.md) are inside the same 64-plane call starting at 128. Their time weights and channel weights come from the same low coordinates. For a fixed layer let u be the time vector set to zero on padding. Let α and β be the two actual head weights including the high address and call coefficient. Then

    s[h,i] = S[h] u[i]                         S = 2(α − β)
    r[h,i] = R[h] u[i] + μ P[i]                R = α + β.

P indicates the rows affected by the later shift. [The μ used with multiplicities](I0172-late-residues.md) applies to all rows. [The paired test](I0180-slack-weights.md) shifts only padding. Restore the missing winner with the original unshifted weights before either shift. Keep the extra coefficient on marked keys separate. A carry changes the relation checked against the short words, not the time address.

Use the same rectangular coefficient matrix C for all heads at this fraction point. Its row mass is M. Project once onto Cᵀu for the unpermuted value read, u·M for the output read and u on the high rows for the missing winner. Use the two scalar products ⟨u,M⟩ and ⟨P,M⟩ for the constant part. The projection removes no selected-key obligations. The two heads of a KV pair can add their weights on the common value vector. Their output vectors remain distinct.

## A second use at the selected-key terminal

There are four factors at the row terminal. Their head coefficients are the original score gain, the same gain, the missing-winner multiplier times S, and the signed fraction coefficient times S. Their respective time vectors are the score time times its mass, the score time times the reversed high score weights, the high rows of u, and those rows times the reversed high fraction weights. Project these four vectors only once per layer. Use both terminal head equalities on each head before adding. No equality evaluation is inverted. Score and fraction points need not coincide.

Apply only after the complete pair of planes has been read and when address checking is active. Compare the four intermediate projections, all public terminal claims, the pin and the final result with the existing verifier. Include partial masks, broken groups, ties, Boolean field coordinates, the two shifts and malformed proofs. Count vector operations, peak memory and whole-request time independently. This change should require no new proof messages or random draws. It does not eliminate the prover’s evaluation of the individual exponentials or the public rotation table.
