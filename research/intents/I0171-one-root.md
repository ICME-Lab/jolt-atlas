---
id: I0171
from: [I0001, I0030, I0106, I0111, I0113, I0120, I0148, I0150, I0168, I0169, I0170, F0299, F0300, F0301, F0302, F0356, F0357, F0912, F0942, O0010, O0033, O0034, O0035]
keywords: [Akita, group-local point, deferred opening, multiple commitments, Fold, memory lifetime, Qwen3-0.6B, batched verification]
---

# Can the entire Q10 request end in one Akita opening?

[O0035](../observations/O0035-akitagroups.md) predicts a reduction in the recursive part of the attention and state proofs. The [two-client experiment](I0113-bundle.md) used three groups with different points. Here the user receives all the public files and every check belongs to one statement. Investigate whether the weight and digit groups can also join the final opening. Check the effect on the lifetime of private data.

## What is shared

[Akita's grouped relation](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/advanced-relation-layouts.md#L41-L139) has a single opening-commitment map D on concatenated opening digits. Each outer commitment retains its own consistency, A and B equations, response and decomposition. Keep separate claim arrays even when two groups happen to have equal widths. Follow [the public group order](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-types/src/opening_claims.rs#L12-L94). The library puts the final group first internally when it constructs the relation.

Retain the inputs to the three existing arithmetic reductions. The state reduction consumes the digest of the entire preceding attention reduction, which in turn consumes the digest of the model reduction. The ordinary PCS openings use those digests but their proof bytes never enter a later reader. This permits deferring the PCS checks. The claim list must still include the point, evaluations, commitment and profile of each read. Authentication of one combined linear combination at an arbitrary common point would not imply this. Distinguish the binding of a fixed arithmetic transcript from its Fiat–Shamir analysis.

## Comparisons

- Existing proof with a model and digit opening, attention opening, and high and state opening.
- Separate model and digit opening followed by one opening on attention, high and state.
- One opening on weights, digits, attention, high and state. The registered weight commitment, model constants and digit encoding should stay unchanged. Preserve all early absorptions and the independent late high read.
- Use one setup with public capacity sufficient for every claim in a batch. Compare approved profiles and actual wire costs, including the catalog. Do not count a dropped file as zero if its contents are merely repeated in another proof.
- Check whether the retained model digit columns or the attention group produce a larger live peak during the other reductions. Inspect witness lifetimes in addition to measuring process maxima. Test the public verifier on altered local claims, misordered groups, mismatched plans and corrupted openings. Compare the full requested inference with the original registration at each panel size.

## Result

[O0045](../observations/O0045-combined-opening.md) compares both layouts on eight real requests. In the five-group case the 1,001 predictions have [76,148 bytes of openings](../../bench/akita-opening-chain/results/single/sizes.csv). The original three calls used 225,254 bytes. The [six-group case](I0172-late-residues.md) uses 76,108 bytes. The [planner condition](../observations/O0040-aligned-openings.md) matters for the model reader.
