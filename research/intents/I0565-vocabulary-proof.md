---
id: I0565
from: [I0001, I0085, I0099, I0103, I0111, I0140, I0154, I0155, I0162, I0205, I0216, I0432, I0485, I0559, I0560, I0563, I0564, F0252, F0253, F0254, F0255, F0256, F0257, F1363, F1468, F1482, F3301, F3303, F3304, F3306, F3779, F3784, F3802, F3803, F3804, F3805, F3807, F3809, F3814, F3815, O0261, O0264, O0265, E03971, E03972, E03973]
keywords: [Akita, vocabulary projection, sampled decision, ordered prefix, commitment, sparse score, public direction, two poles, joint opening]
---

# Can all ordered vocabulary proofs end at one model opening?

Isolate the [complete chain](I0559-connected-claim.md) from its final H onward. Consider a signed model registration binding W, its radii R, public final gain γ and all zero padding. Give the verifier the supplied H with ‖H‖≤32786 and the public policy and tokens for every required prediction. The verifier can compute y=γH, nearest q and the error bound directly. This public control exposes H and every reported score. Ultimately require the previous normalization to furnish H and tie the embedding to the same model registration.

Bind the chosen prefix IDs and actual raw scores, sampled ceiling, all sparse reports, block layout and range histogram before drawing the first comparison challenge. No decision has to match the supplied token for an evaluation proof to exist. Check the ordered prefix, the last-ID tie adjustment, all exceptional raw comparisons and the policy separately. For a reproduction claim require an exact match and the correct end at *every* request.

## From one product to one score table

Use the [two-pole product](I0216-two-points.md) on the virtual words with an explicit zero on each inactive leaf. Direct occurrences use a signed displacement in multiples of 65536. Only negative displacements demand original comparisons unless the entry is already an exact leader. For each [passing block](I0563-vocabulary-blocks.md) send the high word of its slack, then include only the implicit low word in the histogram proof. Reconstruct and check the entire two-word interval, and charge those high bytes. Optionally use the [affine corrections](I0564-vocabulary-repair.md) with sparse linear equalities. Such an equality applies even if the associated dot product is separately required on y.

For grouped sites use a single contraction of the doubled sum of low digits and its random sparse reports. Expand it as

    Σₜᵢ Aₜᵢ rₜᵢ² + Bₜᵢ rₜᵢ + Cₜᵢ,     rₜᵢ=Lₜ−eₜRᵢ−Wᵢ·qₜ.

Here L=floor(T/s) before subtracting the radius allowance. Place each constant exactly once. Use the true product interpolation weight of every active word and zero weights elsewhere. The padded score variable has a fixed extension, for example zero. The verifier can sum the final coefficient weights by aligned block and differences on the list. The polynomial at a non-Boolean point uses the separately folded coefficients and r. Enforce the final r via the same signed matrix as the original scores.

With ordinary direct words only, split the product into slabs of complete tiles. Within one product projection the low ten row bits have one equality vector. Contract all higher weights on the actual residuals. This yields one 1024-entry vector per projection. Check the dot product with that projection's low equality weights. At the final row point reduce the model term to a coefficient on each tile and channel. This control pays for a linear projection and never needs the dense quadratic table.

## Exact edges with the same row challenges

For every original score bind its signed value vₖ, time tₖ and tile-row pair (bₖ,iₖ). Authenticate the relation Σₖ ξₖ vₖ=Σₖⱼ W[bₖ,iₖ,j] ξₖ y[tₖ,j] with independent fresh tags. First reduce the edge bits. The two terminal factors for channel j now use the same edge interpolation weights λ. Define

    S[b,i] = Σ_{k:(bₖ,iₖ)=(b,i)} λₖ,   Y[j] = Σₖ λₖ ξₖ y[tₖ,j].

Apply [row-first](I0099-row-first.md) to Σᵢᵦ S[b,i] (W[b,i]·Y). Issue its messages alongside those for the low ten bits of the grouped sum or the direct projections. Bind every message in a round before sharing a challenge. Check both claims. Where a block selector is identically zero, skip its dot products only until the first round that mixes it with active blocks. Keep W at the shared row point ρ for all columns. Finish any remaining tile and time rounds of the dense reduction before the next independent merge.

At this point the two claims about W have the form

    Σᵦⱼ W[b,ρ,j] X[b,j],   Σᵦⱼ W[b,ρ,j] S[b,ρ] Y[j].

Derive X from the direct projections or from the single grouped r value. Use [F0256](../Akita/SharedRows.lean) after a fresh tag. The last ten quadratic rounds reduce the merged channel coefficient to a single scalar per tile, paired with W[b,ρ,σ]. Each tile is a separate column of a single native Akita group with exactly the same twenty coordinates. Bind the full statement, side data and complete reduction bytes to the opening. Verify on the pinned registration without the model. A distinct commitment in the packet cannot select the expected registration.

## Scope

A signed integer reading needs both its field equality and magnitude. For |y|₂≤2²⁹ and |Wᵢ|₂≤2048 use |Wᵢ·y|≤2⁴⁰. Use the [coarse lift](I0563-vocabulary-blocks.md) and actual threshold in every other comparison. Before any policy implication fix the exact rounding at all ties, the same pivot calculation, score monotonicity, and token-indexed tape. A test on the pinned numerical implementation is separate from a proof for every math library.

The finite identities do not prove Akita security, a complete interactive or Fiat–Shamir reduction, or a link from the input tokens to the supplied H. Count the error from the two fixed-set comparisons independently of all transcript reductions, including projection mergers, sumcheck and authentication. Measure proving and independent reading, disclosure, memory, cold registration and warm opening on the same requests, keeping the first and last target and all mismatches.

[F3816–F3822](../Akita/VocabularyProof.lean) and the [axiom audit](../../bench/akita-opening-chain/results/vocabulary-proof/axioms.log) establish the raw and direct lifts, reconstruction of the doubled slack, edge scatter and combined tensor point. They require the checked field equations and independently bound inputs. The sumcheck messages, all registration pins and the policy remain protocol obligations.

[O0266](../observations/O0266-vocabulary-proof.md) checks the complete public relation with one native opening per request and deterministic packet identity. All four panel methods preserve the entire decision vector. The high limbs, equality corrections and a separate score sumcheck matter enough to change the comparison suggested by the count of low words. Retain both direct scales as controls. [I0566](I0566-cuda-readout.md) asks which costs survive on the intended hardware.

On [the partial CUDA implementation](../observations/O0267-cuda-readout.md) the long warm ordering reversed. The small packet and reader costs still favor the direct method. Neither ordering should decide the design on its own.
