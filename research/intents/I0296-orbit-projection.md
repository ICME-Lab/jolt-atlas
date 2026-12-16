---
id: I0296
from: [I0001, I0010, I0011, I0014, I0018, I0038, I0046, I0051, I0103, I0111, I0114, I0171, I0230, I0231, I0236, I0248, I0253, I0265, I0266, I0273, O0087, O0115, F0010, F0049, F0051, F0288, F1819, E02403, E02404, E02405, E02407, E02408, E02409, E02410, E02411]
keywords: [negacyclic ring, short random projection, row contraction, unit differences, sparse Fold, model registration, common partials, Akita]
---

# Can a short ring projection remove later scans of registered weights?

The [coded-row study](../observations/O0115-coded-rows.md) retains only a few rows, at considerable cost for producing them, storing candidate use cases or authenticating the right images. Look for a projection taken directly while the weights are resident. It must be fresh after the row claims are bound. The model may have many layers and experts, or a single dense product. Compare with [the ordinary grouped opening](../observations/O0087-layer-groups.md) and with the one-root route including its later passes.

## Two possible algebras

One way to preserve the intended field uses short balanced base-B digits for both the weights and a field-valued projection of the rows. Multiply in the digit index first. For weight digits wᵢₐ and projection digits sᵢᵦ take

    zₜ = Σᵢ Σₐ wᵢₐ sᵢ,ₜ₋ₐ.

Evaluating the polynomial in t at B gives the desired field dot product. For two components, d weight digits and m projection digits this uses 2(d+m−1) rows. For instance B=4 and seven digits in [−2,1] cover signed 13-bit weights. Each selector digit ±1±2 uses independent bits before conditioning the 64-bit input u on u<p. The affine value 2u−(2⁶⁴−1) is then uniform modulo the odd prime. This gives 76 physical rows and potentially expensive digit products. The signed source limit applies to every projected coefficient. This is a comparison idea, not a verified Akita realization.

Alternatively use a ring already supported by the [Akita folding equations](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/akita-fold.md). A single random row over that ring can have as many choices as the large field projection. It acts by sparse shifts on aligned short integers. The application must expose full ring-valued partials for that to help.

## What must be fixed

Split the columns of a matrix W into an orbit of S coordinates and other coordinates j. The row index is i. Within one layer let xⱼ be a common local input projection, with the last S coordinates still free. Write the S coefficients as one element of the module over the challenge ring. Bind

    Yᵢ = Σⱼ xⱼ Wᵢⱼ

for all rows before independent draws cᵢ. Ordinary row and orbit masks on Y recover the required terminal. The intended equality becomes

    Σᵢ cᵢ Yᵢ = Σⱼ xⱼ Zⱼ,     Zⱼ = Σᵢ cᵢ Wᵢⱼ.

Every term needs the same linear map on its right. A sum of heterogeneous applications generally fails. If the input projection does not separate, either realign the axes, keep several maps, or price the corresponding correlation on a full ring. If the layers use different input points, keep the projected sources for a later common reduction. A single late opening must still check the separate claims. A provably correct reduction has to include the cost of binding and using all these partials. Linear tests on the scalar values alone cannot justify the ring equation.

## Detecting a fixed false vector

Let p be prime, p≡5 mod 8. Write m=2^(d+1). In the ring defined by U^(2m)+1, choose r²=−1 in the base field. The factors U^m±r are irreducible because p has multiplicative order m modulo 4m. The calculation uses the exact power of two dividing p^(2^d)−1. For distinct degree-below-2m vectors let a,b be the differences at one low and the matching high coordinate. If a²+b²<p at each pair then divisibility by either factor would force every pair to vanish. The difference is a unit and remains so in a larger commutative ring respecting the same relation.

For p=2⁶⁴−59, S=128 and 31 distinct signed shifts, the full support size is

    C = binom(128,31) · 2³¹ = 1046949673839956231392050469602223718400.

Fix all but one row with nonzero discrepancy. Two successful challenges for that row would make a unit annihilate a nonzero element. Hence the ideal independent experiment accepts the false vector in at most 1/C of cases. The [formal results F2066–F2075](../Akita/OrbitProjection.lean) include the support count, sign representation, generic unit test and exact collision count, with [axiom checks](../../bench/akita-opening-chain/results/orbit-projection/axioms.log). They require neither independent errors at different coordinates nor an integral domain for the module action.

## Remaining cost and binding questions

The [linear inner image](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/commitment.md#from-a-table-to-inner-commitments) can use the same sparse shifts when row blocks are aligned. The [outer image](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/commitment.md#the-outer-commitment-and-public-payload) requires a fresh decomposition. Do not combine compressed commitments as though this map were linear. Investigate whether splitting weight digits in advance is preferable to retaining wider responses and authenticating their shortness. Compare with ordinary Fold directly. Reusing its mathematical equation does not grant the [existing binding guarantee](https://layerzero-labs.github.io/akita/foundations/pcs-and-binding.html) to an altered transcript.

Assess the cost of revealing or checking the inner images, the number of aligned blocks, the live source, accumulator range, extra layers of commitments and the order of challenges. Compare the price of the application checks on both sides of the draw. Distinguish a fixed-model bound, a tail estimate for honest arithmetic, and an admission test for a malicious prover. The projection count does not cover hash sampling, nonce selection, retries, adaptive registration or recursion.

[Opposite-half keys](I0531-half-keys.md) use the same Gaussian obstruction for a different purpose. A matched half-factor can certify a whole weakly scaled difference under a squared norm cap. Even the smaller carriers can then place two pairs in two residues.
