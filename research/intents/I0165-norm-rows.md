---
id: I0165
from: [I0001, I0109, I0111, I0139, I0146, I0147, I0148, I0150, I0151, I0154, I0156, I0161, I0162, I0163, I0164, F0058, F0332, F0333, F0674, F0676, F0709, F0715, F0757, F0803, F0817, F0835, O0014, O0015, O0026, O0027]
keywords: [RMSNorm, normalization, reciprocal rounding, committed rows, redundant radix, Qwen3-0.6B, attention, Akita, range proof, virtual lookup, sumcheck]
---

# Can the state opening absorb all Q and K normalization certificates?

The [prefill measurement](../observations/O0027-prefill-witness.md) still sends at least 2,064,384 bytes of Q/K normalization labels per long request. The verifier decodes one square root and a division for each of 688,128 labels. A direct precedent is [FlashProve §11.2, the row of digits](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L544-L568). It commits root and division data along with other digits. [I0151](I0151-root-interval.md) used a public cell to avoid committing the row. Here the existing Akita state planes have the right dimensions to absorb the short parts, and the uncommitted parts can be the virtual leaves of the [existing product reduction](I0147-residual-product.md).

## A certificate with eight short committed words

Let S be a sum of 128 squares with 0 ≤ S ≤ 2⁵³. Let h = floor(sqrt(32S+4295)) and q = floor((2³¹+h)/(2h)). Write

    h = h₀ + 2¹⁴ h₁,       q = q₀ + 2⁸ q₁.
    A = 32S + 4295 − h²,   B = 2h − A,
    C = 2³¹ + h − 2hq,     D = 2h − 1 − C.

Commit the four input limbs and one high limb for each distance. Check these eight words and the four expressions distance − 65536·high in the same R16 table. Store unsigned u as the signed Akita coefficient u−32768. The argument must constrain every word through the product. A signed honest encoder supplies no range guarantee to the verifier.

Overlapping limbs are intentional. Every accepted decomposition bounds h below 2³¹ and q below 2²⁵, even if a low limb exceeds the honest radix. These inequalities give headroom for lifting the four equations from Fp64. The remaining nonnegative inequalities force the exact root and reciprocal. The full words need not have unique decompositions. The downstream scale bound in F0674 then applies with energy 8S. Using two unrestricted base-65536 limbs for each operand would need a different argument about modular wraparound.

For comparison, the [floor quotient hyperbola method](https://arxiv.org/abs/2212.11689) suggests using h while h < 32768 and q afterward. This encodes the exact scale in at most 65,472 labels since h ≥ 65. However, the preimage of a single small q can span more than 65,536 energies. The public scale alone cannot replace the interval and two R16 distances of I0151.

## Joining the two proofs

Pack the 28·24 rows at each position across the first 672 state columns, in layer and head order. Use a valid zero-energy tuple on unused cells. Append the eight planes to the 171 already committed in the state group. All commitments still precede the model claims. The common range proof has one 8-plane tree and one 4-plane tree. Both can use the first attention histogram. Even at the longest tested height that block stays below 2²⁸ entries. Count the histogram, padding, domain separation, catalogs and proof overhead explicitly.

At the low-word terminal, only 32(A weight − B weight) multiplies S. Send one claimed aggregate for that part, then draw the fresh coefficient folding this energy claim into the existing attention reduction. Carry the remaining terms with the committed rows. Independently, the old byte-remainder term contains the time vector aᵢqᵢ and the channel vector for the gain. The prover can still use these same coefficients. At the final attention point the verifier knows the authenticated X evaluation, gain contraction and query. Its remaining scalar is therefore a linear claim on q with coefficients proportional to aᵢ times the time equality weight. One such claim suffices across all heads. Do not send 672 new evaluations.

Bind the complete attention reduction to the state challenge domain. Draw independent coefficients to mix both outstanding equations with the existing state claims. At the final state point, evaluate their publicly specified coefficients using their separate channel and time factors. The state sumcheck now needs degree three on both axes. All original range and terminal relations remain required. Using one point for two claims would be unsound if the prover could choose the claims after seeing their mixing coefficient.

## Decision test

Measure full requests against the grouped proof including all additional trees and openings, with a verifier that lacks model weights. Test real, padded, exceptional and long cases. Force wrong witnesses under fresh transcripts. Compare using the original token file, the same inference arithmetic and the same digit commitment. The order change retains the state witnesses during attention. Count this memory, transfer and the verifier's extra work. The commitment scheme is still unmasked. Removing the public labels is a communication result and gives no zero-knowledge guarantee.

## Result

[NormRows](../Akita/NormRows.lean) proves the certificate, its integer lifting conditions and the projected reads. [O0029](../observations/O0029-norm-rows.md) records the full requests and the importance of using two different time vectors per layer at the byte-remainder boundary. [The public examples](../../bench/akita-opening-chain/research/causal/README.md#check-committed-normalization-rows) include an independent verifier and the replacement state catalogs. The raw label stream is absent and the attention commitment itself is unchanged.
