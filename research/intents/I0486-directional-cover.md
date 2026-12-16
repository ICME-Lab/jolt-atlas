---
id: I0486
from: [I0001, I0085, I0099, I0131, I0132, I0133, I0204, I0405, I0485, F0543, F0544, F0545, F0557, F0563, F1354, F3303, F3304, F3306, O0059, O0197, E01241, E03447, E03449, E03450, E03453, E03454, E03455]
keywords: [vocabulary cover, orthogonal projection, integer Gram determinant, representative, synthetic anchor, signed displacement, nearest centroid]
---

# How much can one freely chosen short vector certify about many predictions?

The [earlier cover](I0131-head-cover.md) used an actual query as the representative. The [coarse argument](I0485-coarse-winner.md) allows an arbitrary integer anchor u. Put it between several high-confidence queries and use a separate limit for each authenticated weight radius. No choice of u specifies the model output. The requirement is still the first maximizing ID at every original prediction.

## An exact integer cap

Let y be a true normalized query. Let w be a vocabulary vector with ‖w‖²≤E. To prove ⟨y,w⟩<H assume H≥0 and put

    A=‖y‖²>0, B=⟨y,u⟩≥0, C=‖u‖²
    h=⟨y,w⟩, J=⟨u,w⟩.

Suppose h≥H. Project w and u away from y after multiplying them by A. Integer Cauchy on the residuals gives F3307 and F3308

    (AJ−Bh)² ≤ (A‖w‖²−h²)(AC−B²)
    H²≤AE
    AJ ≥ HB − floor√((AE−H²)(AC−B²)).

The last inequality uses monotonicity only on h≥H, the nonnegative sign of B, and the integrality of the product. Consequently there are two cases.

- For AE<H² no such failing w exists. One may omit a comparison under an authenticated bucket mask or use J≤floor√(CE) if keeping the complete rectangle.
- Otherwise a sufficient upper limit on J is

      K = floor((HB − floor√((AE−H²)(AC−B²)) − 1)/A).

F3309 proves this rule. F3311 shows why a unit matters even at zero discriminant. The cap does not require a nearly parallel representative or a search for individual rational multipliers. For negative H or B one can keep the ordinary direct check. Signs, energy and the radius are part of the hypotheses. Lift the three integer products with F1354 under signed coordinate bounds, then use wide integer arithmetic outside the field for the discriminant. In the screen a single A is charged per query, B per query and C per anchor. Authentication of the unit-cost bounds and coefficients remains open.

## Sharing across rows

In each group and weight bucket put L=min K over assigned queries, including the trivial bound for vacuous cases. Encode J by a single virtual word r=L−J−a in [0,65536), with a signed indexed displacement a. F3303 lifts this relation. Nonnegative displacements give J≤L. With a negative displacement the bound is J≤L−a. At each member whose own K still covers L−a no direct product is needed. F3310 supplies the implication even for a noncanonical displacement.

For a Q10 winner with rounded score z take H=1024z−512 as the first forbidden value for earlier IDs. Use the same strict threshold for later ones in this sufficient test. Every remaining exact edge uses its own correct tie adjustment, as does the vote for the named winner. F0190 applies to that union. Keep the distinct original winning products. A decision on unsupported inputs can always use the full comparison.

## What has to be paid for

The prover can supply the group assignment and signed u without proving the search procedure. The verifier checks membership, signed bounds, Gram products and bucket limits. To evaluate the threshold contribution at a product point, sum the vocabulary weights once per registered radius bucket and the time weights once per anchor. The displacement list needs an authenticated sparse evaluation, legal index checks and consistency with all required direct edges. F3306 allows the extra vocabulary read to enter the [row-first proof](I0099-row-first.md). Even at low density those edges can touch almost the entire tiled model.

The [same-state screen](../observations/O0198-directional-cover.md) compares singletons, the original assignment and a new hierarchy. The unit radius rule makes substantially fewer anchors possible, but reusing a measured cut across other prompts or paying for the original assignments for free would overstate the evidence. A pricing rule for the sparse edge read is the next decision. See [DirectionalCover](../Akita/DirectionalCover.lean) and [axioms](../../bench/akita-opening-chain/results/directional-cover/axioms.log).
