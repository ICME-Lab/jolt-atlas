---
id: I0209
from: [I0001, I0145, I0172, I0179, I0180, I0181, I0187, I0191, I0202, I0205, I0207, I0208, F0534, F0663, F0664, F0665, F0666, F0667, F0949, F0953, F0954, F0955, F0956, F0960, F1059, F1060, F1191, F1343, F1417, O0062]
keywords: [LogUp, local poles, affine batch, weighted multiplicity, causal attention, missing key, shared numerator, Akita]
---

# Can only the slopes of the late rational check be split?

[Sable §7.3](https://arxiv.org/pdf/2611.14083#page=24) combines the fraction sums of chunks with random coefficients. [Bypassing the characteristic bound in logUp](https://opencryptology.org/2024/2067/versions/20260428T172000Z.pdf#page=8) uses column weights. [The earlier chunk construction](I0181-chunked-residues.md) commits one weighted table per group. [The existing ten-plane version](I0172-late-residues.md) instead holds both a count and a weighted sum. Can the weighted sum remain global even while the pole budget depends only on a small group?

## Candidate

In a fixed partition, let Uᵢ be the key, wᵢ its weight and j its group. Bind a single Cₐ for the sum of all wᵢ at each public key a. Bind mⱼₐ per group and the unshifted read E = Σₐ e(a) Cₐ. Only then draw a vector μ and pole z. Require nonzero denominators and the genuine equality

    Σⱼ Σᵢ∈j (wᵢ + μⱼ)/(z − Uᵢ) = Σₐ (Cₐ + Σⱼ μⱼ mⱼₐ)/(z − a).

The existing seven trees can still add their fractions directly. Reduce one table tree with an extra linear combination of count columns at the same Akita point. Keep the constant and all slopes bound before any μ or z. If a fixed wrong key appears in group j, only its coefficient of μⱼ needs to be a nonzero rational function. This slope has poles from group j and the public table. The intercept may contain every other pole. If all keys are valid and the global read is wrong, the intercept has only public poles. Outside the exceptional poles and roots a single affine test should suffice for arbitrary other coefficients, including cancellations among repeated keys. Prove it even if claimed counts are arbitrary field elements.

## Costs and limits

At the full height there are seven four-layer groups of 2²⁵ keys each. With independent count columns that is 22 short planes including the eight for C. The aggregate m would be two planes. An incorrect constant cannot be repaired by choosing C after μ. The raw support argument only needs group size below the characteristic. Separate the true GKR comparisons, the earlier visibility of the weight projection, the mark adjustment for extended gaps, extraction of common witnesses and the sponge model. Measure the costs of building and opening more planes and of sampling a longer vector.

## Result

[F1432–F1443](../Akita/LocalSlopes.lean) prove completeness, the affine reduction, a pole bound from a single chosen coefficient, the two-case soundness result and the terminal identity. See the [axioms](../../bench/akita-opening-chain/results/local-slopes/axioms.log). One losing coefficient can be selected before the pole is known. Its cleared numerator costs at most its number of distinct poles minus one. Outside these roots a fresh vector costs at most one further field unit. The proof allows arbitrary claimed count values in the field. Only the true multiplicity of a missing key needs to be strictly below the characteristic.

The groups need not match the fraction subtrees. At height 1,024 four groups of seven layers require 16 planes, yet retain the same local 18-bit work price as seven groups at target 120. The smaller seven-group loss could still matter under a sum over addresses. Evaluate the two costs separately.
