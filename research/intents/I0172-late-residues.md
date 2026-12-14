---
id: I0172
from: [I0001, I0025, I0128, I0145, I0148, I0150, I0156, I0158, I0167, I0168, I0169, I0170, I0171, F0069, F0656, F0660, F0661, F0662, F0663, F0664, F0665, F0666, F0667, F0702, F0705, F0756, F0757, F0760, F0784, F0878, F0889, F0890, F0912, F0928, F0929, F0932, O0032, O0034, O0035, O0036]
keywords: [weighted lookup, Logup*, LogUp-GKR, late commitment, Akita, quotient membership, weighted residue, multiplicity, full table]
---

# Can one late Akita group remove both the weighted residues and the quotient count tree?

[O0036](../observations/O0036-reciprocals.md) still sends 154,896 bytes of extension-field values and an 8,192-byte bitmap for the quotient lookup on p1001. The fixed support and unweighted multiplicities also impose work in the state reduction. Seek a full-domain relation with a fixed wire length and one small extra group in [I0171](I0171-one-root.md).

## Existing ingredients

[The one-head implementation](../../bench/akita-opening-chain/research/attention/head.rs) in [I0145](I0145-head-check.md) already uses a second Akita commitment to weighted residues, after the linear coefficients are fixed. It packs two extension coordinates in 16-bit units. [Logup*](https://opencryptology.org/2025/946) uses weighted aggregation for indexed lookups and [LogUp-GKR](https://opencryptology.org/2023/1284) reduces a rational sum to a numerator and denominator at a random point. [FlashProve §11.3](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md#L92-L106) represents lookup multiplicities in bit planes.

Here all 448 heads already share the same integer map e(u) with 65,536 possible keys. The folded triangle, omitted maxima and paired fraction trees are [existing reductions](I0150-shared-attention.md). Use the actual post-range coefficients w of this proof. The question is how many separate count and table relations must survive when the later group is shared and the original denominator checks are reorganized.

## Order

1. Fix all original witnesses. Keep the scalar range trees and their committed multiplicities. Drop the quotient support and its entire 32-plane multiplicity panel. Keep U in the same attention group and retain the existing checks of its signed read and its remainder.
2. After the range queries, accumulate the original unshifted weights Cᵤ and the counts mᵤ over the whole folded rectangle. Include padded entries. Apply the omitted maximizing-key correction exactly as before. Encode C in eight signed 16-bit planes and m in two more, each over all 65,536 indices. Commit all ten planes in one new group and absorb the claimed E = Σᵤ e(u) Cᵤ. Only the decoded field values matter. There is no need for an integer range proof of the supplied m on this side.
3. Draw independent μ and z. Compare

       Σᵢ (wᵢ + μ)/(z − Uᵢ)  =  Σᵤ (Cᵤ + μ mᵤ)/(z − u).

   Reject either zero denominator. The shift adds one constant per actual fraction leaf, including a leaf with weight zero. It never enters the separate correction for omitted maxima or the value E. In a valid lookup every repeated key contributes exactly its multiplicity to the coefficient of μ. For a key outside the table this coefficient is a positive natural below the field characteristic. It cannot be removed by setting w to zero. Group equal poles before bounding the root count. Both supplied arrays and the key-side weights must be fixed before both draws.
4. Reuse the existing fraction reductions on the left. On the right use one additional depth-16 fraction tree. At its leaf the denominator is z minus the affine index evaluated at the leaf point. Its numerator and E give two linear queries of the same committed planes. Reduce them with a fresh mixing coefficient to one point. The public exponential table depends only on the top 12 bits, and the other terminal is an equality weight. The verifier can avoid all per-bin divisions and any length-65,536 extension table for these two queries.
5. Keep this group in the final Akita opening. The commitment must be read before μ and z and must be the same commitment verified at the end. Check full individual requests, regenerated witnesses with inconsistent residues, support-free counts, mode separation, memory and communication. Include scalar counts, tree work and PCS costs when estimating any net gain.

## Algebra

[F0949–F0967](../Akita/LateResidues.lean) group the actual folded entries over the union of all key values and the public domain. They require neither correct support metadata nor a digit range proof on the submitted counts. In F0955 both arrays and the underlying key weights are fixed. If some key is missing or the original exponential sum is wrong, the fraction check accepts at most a fraction (number of distinct poles)/|F| of all challenge pairs off the poles. The verifier rejects poles. In the largest example the numerator is bounded by 234,946,560. This is one conditional term in the error analysis. The two early-challenge examples, the linear queries, the public terminal, signed encoding and the length calculation are separate [checked propositions](../../bench/akita-opening-chain/results/late-residues/axioms.log).

## Result

With 9,681 occupied bins, the [p1001 comparison](../../bench/akita-opening-chain/results/lateall/sizes.csv) removed 8,192 support bytes, 16(9,681 + 448 − 350) attention bytes and 32 state product bytes. That saves 164,688 bytes outside the opening, including the added read. Both versions use a single combined opening in the [comparison against the original bin format](../../bench/akita-opening-chain/results/single/sizes.csv). The [conditional arithmetic error](I0179-comparison-risk.md) is separate from the Akita assumption.
