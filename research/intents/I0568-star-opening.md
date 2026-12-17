---
id: I0568
from: [I0001, I0099, I0155, I0204, I0486, I0529, I0559, I0565, I0567, F0253, F0256, F0435, F0740, F0751, F1363, F3563, F3819, F3821, F3822, O0019, O0198, O0261, O0264, O0266, O0267, E03990, E04001]
keywords: [tied embeddings, vertex cover, matching, sparse exact score, star decomposition, repeated token, terminal projection, Akita]
---

# How many rows must a joint input and output reduction carry?

The [exposed readout](I0565-vocabulary-proof.md) reduced one bilinear row per exact token-position pair, including every leader and rescued outsider. The [implicit residual path](I0529-prefix-terminal.md) can ask for the initial embedding at its time and channel point after fixing all stage reads. It then needs the same matrix in the opposite part of the proof. Reuse the principle behind the [input transport](I0155-embedding-link.md) without revealing any of the input embedding rows. Ask how much of both jobs fits the existing exact reduction.

## Price a cover, keeping all constraints

Write Wᵢ for an ID row, yₜ for each query and zᵢₜ for independent tags on the required raw scores. Zero coefficients denote omitted pairs. Bind the full list of IDs, scores and comparisons before sampling the tags. Add one time vertex with y⋆ equal to the earlier channel weights. Use zᵢ⋆ = η Σ_{k in live with tok(k)=i} pₖ. This adds ηv to the claim, where v is the unscaled embedding read E(p,c) fixed before sampling η. Account for the exact factor 2²⁴ on the chronological side. The channel weights and time selector are prebound too. The chronological proof must use v at the same point, and must check its entire remaining prefix expression and padding. This is just one end of the join.

Partition the coefficients into L and R. If edge (i,t) belongs to ID i, add its tag to Lᵢₜ. If it belongs to time t, add it to Rᵢₜ. Each incidence has exactly one owner. Send no new star values. Use one row for each owner.

    ID i     ( Wᵢ,  Σₜ Lᵢₜ yₜ )
    time t   ( Σᵢ Rᵢₜ Wᵢ,  yₜ ).

Pad rows by pairs of zeros. Their sum of channel dot products is exactly the desired claim. Reduce the owner bits with the ordinary quadratic messages. At their terminal point write αᵢ and βₜ for the owner's interpolation coefficient, zero for absent owners. The two terminal factors are linear reads with weights

    sᵢ = αᵢ + Σₜ βₜ Rᵢₜ
    hₜ = βₜ + Σᵢ αᵢ Lᵢₜ.

All cross terms at that point are necessary. Use one joint row-first check on W with selector s and channel vector Σₜ hₜ yₜ. Run the same dense check, channel merge and native model opening. In a private trace the terminal y combination, including the per-channel gain, must also be authenticated. It cannot be reconstructed from H supplied only by the prover.

## Search and limits

An edge cover by stars amounts to a vertex cover of the bipartite support graph. A disjoint matching of the same size proves minimality among these covers. Use the deterministic incidence pattern before the fresh tags. Include every input incidence even if a selector happens to vanish. The extra vertex increases the minimum by at most one, which can still double a padded table. Compare plain time and ID groupings, mixed covers, edge rows, occupancy of selected weight blocks at the existing five-bit cut and added transcript bytes. Price forming the short rows. A smaller cover can require more extension work, and an arbitrary low-rank factorization is a different optimization. The lemma applies also to a sparse bilinear read of experts or positions when both terminal linear forms are available and the support has already been fixed.

[F3830–F3835](../Akita/StarOpening.lean) and the [axiom audit](../../bench/akita-opening-chain/results/star-opening/axioms.log) establish the matching certificate, bilinear and off-grid equalities, extra input term and uniqueness of an accidental cancelling tag. Both source authentications, the range of the scores and the full sparse transcript remain separate obligations.

[O0268](../observations/O0268-star-opening.md) finds a certified smaller mixed cover on all 128 output graphs and all 128 graphs with the tied input. At the original 32-row cut the selector support is much larger than this reduced table. Test the actual integration with a matched control, including the cost of forming the stars.

[O0270](../observations/O0270-support-rank.md) also checks the room left for a more general factorization. On the current output graphs independent mixed stars already attain the lower bound after padding. With the extra input, another test saves one round in only one request per scale. Prefer independent tags here until the support or cost of carrying partial tables changes.
