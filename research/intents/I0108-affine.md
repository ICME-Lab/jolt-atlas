---
id: I0108
from: [I0009, I0048, I0049, I0094, I0106, I0107, F0034, F0035, F0040, F0041, F0229, F0230, F0311]
keywords: [affine span, special soundness, claim batching, extraction, grinding loss, Akita]
---

# Can a linear check with deferred extraction use differences between successful branches?

## What is known?

[Akita’s claim batching discussion](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/transcript.md#the-loss-of-a-claim-batching-challenge) uses one reference branch and N branches changing one coordinate each for N independent field coefficients. The corresponding [coefficient implementation](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-params/src/transcript_grinding.rs#L939-L950) uses N/q. In an [earlier investigation](I0049-source.md), taking two branches per coordinate without a shared reference made density above 1/q sufficient but required up to 2N branches.

The Γ-special soundness of [Attema et al. §1.3.1](https://link.springer.com/article/10.1007/s00145-025-09569-y) requires only that successful coefficients span the space when jointly proving preimages of linear maps. This gives N linearly independent successes and an upper density bound of 1/q for nonspanning sets. This is a known technique. Here we study intermediate LLM claims carrying errors from earlier equations when extraction requires proceeding beyond each response.

## Equation of interest

After selecting 10 coordinates, the [gate reduction](I0094-mlp.md) supplies 84 provisional down values for three tiles in each of 28 layers. Fix them before choosing fresh coefficients η. Assume that later branches allow extraction of the target table w and that working backward through the branch checks gives

`c(w) + Σᵢ ηᵢ δᵢ(w) = 0`

Here δ is the difference between provisional and actual evaluations, and c includes previous errors and terms arising from substituting provisional values. The fresh η does not occur in c. Distinguish weights published by the registrant whose evaluations can already be fixed from online digits extracted later.

Our hypothesis for this equation is that if differences from any reference success to other successes span the whole space over the field, we can determine all δ and c for the same table. If extractions disagree, treat obtaining two distinct values with a common bound image as a separate outcome. Differences in proof bytes alone or signed representations of the same number do not constitute a collision.

We leave sparse ring challenges unchanged. Multiplication by an inverse matrix of dense coefficients fails to preserve short denominators, operator norms and bounds needed for the lattice kernel. Coefficient sequences selected as powers also differ from uniformly sampled vectors.

## Conditional conclusions

We checked the following in [Lean](../Akita/AffineBatch.lean). Let q be the field size and N the number of coefficients.

1. If the set S of successful coefficients occupies more than 1/q of the space, differences η−a span the entire space for any reference success a. By [F0040](../Akita/Dense.lean), S contains two points along each axis, and subtracting their differences from the reference yields that axis direction. We need not actually collect pairs for every axis. Mathlib’s `exists_linearIndependent` selects exactly N differences forming a basis.
2. At most 1/q of all coefficients produce a next difference inside a proper subspace already spanned. The subspace may be chosen adaptively provided it is fixed before the next uniform coefficient draw. Thus if success probability p stays constant across trials, the probability of a useful next success is at least p−1/q. Density barely above the threshold offers no guarantee of finding one quickly.
3. Suppose all successes authenticate a common image and each continuation’s extraction satisfies the equation. For the reference and N selected successes there are two cases. Distinct extractions give two distinct values for the same image. For identical extractions, subtract the reference equation from each equation to get δ=0. Returning to the reference equation gives c=0 too. We have not assumed prior knowledge of δ.
4. At density exactly 1/q, the one-dimensional equation −1+η=0 succeeds only at η=1. This spans the linear space but its difference is 0, missing the erroneous constant term. Conversely, in dimension two over the three-element field, (0,0), (0,1), (1,2), (2,2) have density 4/9. No point has partners both vertically and horizontally, yet the first three determine the coefficients and constant.

|Condition|Successful branches for extraction|Sufficient density for existence|
|---|---:|---:|
|Change one coordinate at a time from a common reference|N+1|Above N/q|
|Separate pair for each coordinate|At most 2N|Above 1/q|
|Independent differences, limited to linear equations over a field|N+1|Above 1/q|

For 84 provisional values, 85 successes including the reference suffice. The ordinary verifier checking a received transcript once does not execute this procedure. The result concerns the shape of transcripts available to an extractor.

## Implications for Akita

Sections 3.8 and 10 of the [Akita paper](https://opencryptology.org/2026/1983/text) use coordinate-specific branches and nested interpolation trees. Their theorems do not allow direct substitution of these independent differences. We must establish the cost of extracting downstream witnesses from each success, conditions for obtaining a short kernel vector from distinct witnesses, multistage composition across the tree, per-branch query costs and noninteractive conversion. In particular, changing one draw changes the other request’s branch too. Conformance of the implementation to the idealized tree in [I0107](I0107-attempts.md) remains unproved.

The [current additional work rule](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/specs/grinding-nonce-encoding.md#claim-batching-sites) selects g per draw to satisfy L·2ᵇ ≤ q·2ᵍ. Here b is the target for that draw, L the extraction loss factor and q=(2⁶⁴−59)². For a draw covering one polynomial in each of 52 groups with b=128, L=52 gives g=6. Even proving L=1 would give g=1. For b=120, even L=52 gives g=0.

Meanwhile the coefficients batching request equations number 28×12+149+11+1+4+1+9×21=691 for Japanese and 689 for English. Assuming the same pricing at b=120, L=691 gives g=2 and L=1 gives g=0. The implementation introduces no such application-side extra work. These calculations illustrate possibilities without changing current security. They save no weight scans or digit openings. A difference of a few dozen hashes here provides no basis for claiming a major speedup of inference proving overall.
