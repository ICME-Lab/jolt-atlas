---
id: I0139
from: [I0001, I0081, I0094, I0099, I0123, I0130, I0133, I0137, I0138, F0176, F0177, F0178, F0231, F0535, F0536, F0537, F0538, F0539]
keywords: [adaptive sumcheck, error polynomial, transcript soundness, gate planes, down projection, multilinear extension]
---

# Under what assumptions does an error persist through the 24-round reduction?

F0539 in [I0130](I0130-suffix.md) required as Guards the availability of an error tree and corresponding root events. We reviewed the formulation for arbitrary interactive parties by [Garvía Bosshard, Bootle and Sprenger](https://arxiv.org/abs/2402.06093) and [ArkLib’s single-round specification](https://verified-zkevm.github.io/ArkLib/docs/ArkLib/ProofSystem/Sumcheck/Spec/SingleRound.html). This check specifically inserts 84 values partway through, stops processing 114 tables midway and checks them later at a point shared with the remaining rounds.

## Constructing errors from samples

Let z be the difference between the claim just before each round and the actual sum. Write m₀,m₂,…,m_d for differences between the d transmitted values and the correct ones. The verifier fills in the value at 1, so the difference polynomial has values m₀,z−m₀,m₂,…,m_d at points 0,1,2,…,d. Here d is 2 for embeddings and 9 for the main part. If the characteristic exceeds d, a nonzero preceding error gives a nonzero polynomial. The prover may choose the next d values after receiving the current challenge.

## Intermediate claims

- At round 10 let a and b be the 84 true and claimed down values. Representing the effect of fixing remaining gates by an arbitrary function J gives error z + J(a) − J(b) + ⟨b−a,ρ⟩. Sample only ρ here after fixing the claim. For a=b the error z remains. For a≠b the linear coefficient survives any change to the constant term.
- At round 14 subtract weight values multiplied by coefficients. The difference stays unchanged for identical values and coefficients. This uses correctness of the final weight opening.
- At round 18 distinguish actual and claimed values for 64 planes in each of 114 tables. Send 63 planes per table and set the remaining plane to 0. If incorrect, the multilinear extension of their difference must vanish at the final 6 coordinates. If correct, subtracting contributions using any function preserves the error.

Acceptance requires a zero final scalar and agreement in every plane check. We want to derive Guards in this error model. Separate requirements are prior fixation of actual tables, the degree and sum of the correct comparison polynomial each round and correct openings. We make no claim extending to Fiat–Shamir or extraction from commitments as in [FlashProve’s soundness theorem](https://github.com/anthropics/FlashProve/blob/main/lean/THEOREM.md).

## Scope guaranteed by the theorem

We proved this implication in [Transcript.lean F0604–F0613](../Akita/Transcript.lean). F0605 ensures we can take just the sample differences at each step from any two message sequences. F0606–F0609 show that a nonzero initial value and zero final value imply at least one adaptive root event. F0610–F0612 handle the two types of intermediate claim. Over the first 10 draws, the additional 84, the next 8 and the last 6, F0613 bounds the density of any accepting set by 217/q.

The condition of zero terminal difference includes agreement between the endpoint computed by the actual verifier and the correct endpoint. In particular, the bound does not apply to experiments allowing arbitrary substitution of claimed weight values. This limitation persists after composition with [I0140](I0140-entry.md).
