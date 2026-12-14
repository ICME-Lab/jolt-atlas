---
id: I0156
from: [I0001, I0145, I0147, I0148, I0150, I0151, I0152, I0153, I0154, I0155, F0655, F0661, F0682, F0721, F0722, F0726, F0734, F0735, F0739, O0016, O0017, O0018]
keywords: [grand product, batched GKR, LogUp-GKR, lookup forest, interleaving, terminal pair, domain size, memory footprint]
---

# Can the last two child evaluations serve different checks without growing the largest tree?

The [equality-round experiment](../observations/O0018-weighted-tree.md) still spends 1,911,808 bytes on the product and fraction streams on p1001. One root per invocation limits workspace, as [I0147](I0147-residual-product.md) intended, but the implementation now sends hundreds of similar reductions. Keep the largest scalar and fraction allocations at their existing algebraic sizes. These are not bounds on the complete process.

## Start from existing lookup forests

[FlashProve §11.1](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L733-L746) packs calls into one key-side product. Its [product level](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L660-L682) already gives both children before their interpolation. [Sable](https://arxiv.org/pdf/2611.14083#page=7) combines the last lookup layer with domain checks. [LogUp-GKR](https://eprint.iacr.org/2023/1284) and [I0152](I0152-tree-endpoints.md) give the fraction merge and difference identities. Keep the Q10 range multisets, row-first model checks and the existing Akita terminal readers. Distinguish the common-claim and separate-claim cases.

## Common linear read

Let T be the padded height. One residual stage uses 4·1024T factors. Four stages total 128·128T, the largest existing scalar tree in attention. Concatenate the four chunks in high bits. At the final point the high-bit weights sum to one. A single z minus the leaf evaluation therefore equals the corresponding weighted sum of the four virtual reads. Charge this target once and multiply the four integrands by their weights. Keep independent challenges for the other reads. Use fourteen groups of four and one of one. A generator should fill one buffer in order.

The last eight of the 200 scalar planes in each attention layer are also linear reads. Form the largest dyadic chunks fitting within 128 planes and within each range histogram. For 28 layers with one histogram use 16+8+4. With four histograms use 4+2+1 inside each group of seven. Keep every histogram intact and introduce no padding.

## Two different consumers

At T=1024, 64·128T = 8T². The second range slice and the gap remainders have exactly the same height and use the same range challenge z. Alternate their factors on the lowest index bit of our adjacent-pair tree. The product is invariant. Before the last line the transmitted children are the two evaluations at the common remaining point. Send the first to the plane reader and the second to the centered score check. Do not infer either from the product alone. A randomized check of one combined value could cancel changes in both operands. Check the two claims through their established reductions with fresh coefficients. Use the original independent trees when the lengths differ.

At any height, adjacent layers have equal-length fractions with the same pole. Alternate two layers at the bottom, bind both final pairs separately through the existing quotient and numerator checks and draw independent coefficients for all four relations. The two input numerators can be regenerated from the linear-size projected values and the original signed quotient words. Start with their merged parents. For two layers of M fractions each, this stores 2M−2 non-root entries, matching the old one-layer tree including its leaves. The first bottom round needs only the projected differences. Its denominators cancel the pole. Count the extra numerator evaluations and test their cost. Shared final coordinates do not justify reusing a mixing challenge.

## Compare the entire request

For a weighted tree of depth b the root, each child pair and all the equality messages total b²+2 field elements for a scalar product and b²+2b+3 for a two-coordinate fraction sum. This excludes the external terminal relations. Pairing saves (b−1)² and b² elements respectively. Check predicted and actual sizes, verifier work, process peak and the gap between saving bytes and saving time. Carry no speed or security conclusions over from the algebra alone.

## Formal scope

[PairedTrees.lean](../Akita/PairedTrees.lean) proves the root identities for a shared binary shape, the ambiguity of inferring children from a root, componentwise projection and the high-coordinate read. F0757 applies when two discrepancies are fixed before a new random coefficient. The implementation must preserve the sampling order. F0760–F0763 cover unmasked wire costs, stored entries and domain sizes. The [axiom report](../../bench/akita-opening-chain/results/grouped/axioms.log) covers these identities. The error argument for a complete adaptive execution with all other reads remains separate.

## Result

[O0020](../observations/O0020-paired-trees.md) compares eight full requests, including two choices of output checks for a 1,001-position response. The uncompressed tree deltas match the formulas on each request. The longer fraction phase merits a separate investigation.
