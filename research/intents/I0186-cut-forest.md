---
id: I0186
from: [I0001, I0147, I0150, I0152, I0154, I0156, I0164, I0167, I0169, I0171, I0175, I0178, I0179, I0182, I0185, F0406, F0757, F0784, F0920, F0921, F0922, F0931, F0976, F0978, F0989, F0990, F1020, F1023, F1024, F1025, F1035, O0034, O0041, O0044, O0045]
keywords: [GKR, grand product, memory lifetime, mixed depths, subtree, low-bit witness, boundary evaluation, equality weights, Qwen3-0.6B]
---

# Can one upper product proof serve ten separately regenerated lower trees?

The largest arithmetic file of the [p1001 packet](../../bench/akita-opening-chain/results/wideall/compare.csv) is attention at 342,752 bytes. Ten scalar product proofs use 6,698 extension elements. [O0041](../observations/O0041-tree-peak.md) makes a dense combination of all ten expensive.

## Prior methods

- [FlashProve §11.1](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L733-L746) uses the power-of-two geometry of local checks. [I0169](I0169-packed-forest.md) and [I0175](I0175-multiple-roots.md) already exploit it within memory limits.
- [Jolt on batching](https://jolt.a16zcrypto.com/how/optimizations/batched-sumcheck.html) and [deVirgo](https://arxiv.org/pdf/2210.00264#page=8) share proof messages across related instances. Keeping all the large instances live during those rounds is expensive here. [Time-Space Trade-Offs for Sumcheck](https://opencryptology.org/2025/1473) motivates distinguishing retained field tables from repeated work on a smaller source.
- [Celer §3](https://opencryptology.org/2026/1453/text) analyzes the query product and the histogram powers separately, including a Quark reduction using committed intermediate values. Here the Akita inputs are small integers and their early commitments already exist. Avoid an extra PCS on late products. Recheck the time spent rebuilding them instead.

## Construction for a 1,024-row request

Keep four distinct histogram polynomials, each with an independent shift. Handle the twelve normalization planes separately as before. Each histogram has 242,221,056 ordinary leaves in subtrees of depths 26, 26, 26, 25, 22, 21 and 20. Every position follows the [packed call order](../../bench/akita-opening-chain/research/qwen-fold/packed.inc). Pad each group to 2²⁸ with product units. A zero word would give a factor of the random shift and could change the comparison at zero.

Choose a cut c below each subtree root, measured in levels from the leaves. Build one product per 2ᶜ consecutive real words and constant ones above the unused suffix. The upper tree has depth 30−c including two high bits for the histogram. Send the four separate products. Apply the existing weighted reduction from depth two down to the cut. Product cells are regenerated from the original words and use the original shift of their histogram. No intermediate opening is needed.

For each of the three 2²⁶ pieces pair adjacent histograms. For every smaller piece join all four histograms. These are the ten original work units. A unit of local depth e with 2ᵏ histograms has the low e−c bits of the cut point and the first k histogram coordinates. The intervening bits specify its aligned offset and the remaining histogram bits specify its group. Check both endpoints of the last upper reduction by summing the two local endpoints with those fixed-address weights. Add one times the remaining weight for the padding. Never divide by a selector, which may be zero. The prover can copy the local endpoints from the last upper sumcheck as its low coordinates disappear.

Bind every pair before a fresh shared fold. Any fixed false endpoint pair then gives the wrong local value except at one field element, even when all units reuse the draw. Run c more levels independently for each unit. A unit's two last levels can reuse [the checkpoint](I0178-checkpoint.md) and [the low-bit grid](I0164-product-leaves.md). The final points feed the unchanged range, virtual gap and Akita opening relations. Keep the size and domain of each individual comparison from [I0179](I0179-comparison-risk.md). Do not assert security of the composition from one conditional test.

## Cost test

For c = 5 the upper reduction and its four roots cost 25² elements. Each local depth n costs two endpoint elements plus n²−(n−5)², with n = 27 seven times and 24, 23 and 22 once each. The difference from ten complete proofs is 59,568 bytes before Akita serialization changes. The live upper levels occupy 1,073,741,792 bytes. The lower levels can be scheduled after releasing those levels. Count the extra scan of the original 968,884,224 real words, construction of the cut cells and regeneration of each lower proof. Measure peak physical footprint, wall time, independent verification and changes to proof files with the same inference. Evaluate the case c = 6 if the upper levels create a new peak.

F1137–F1151 derive the local endpoint reads and the test with a common fresh coordinate. F1147 exhibits a nonzero mismatch after a reversal of the message order. F1150 and F1151 count arithmetic messages and upper storage. See [the formal statements](../Akita/CutForest.lean) and [the axiom audit](../../bench/akita-opening-chain/results/cut-forest/axioms.log).
