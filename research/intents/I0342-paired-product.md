---
id: I0342
from: [I0001, I0154, I0194, I0216, I0220, I0286, I0288, I0289, I0335, I0337, I0338, I0341, F0534, F0734, F1226, F1227, F1479, F1967, F1992, F2374, F2382, F2386, F2387, E02598, E02599]
keywords: [one product, paired keys, quadratic sumcheck, rank one, shared shift, affine projection, physical transpose, range proof]
---

# What does the extra high-key product cost?

For the [paired alphabet](I0341-paired-keys.md), checking a square and all private first moments separately could remove its benefit. Instead make the projection itself give a factor of the denominator polynomial after subtracting a public constant.

## Bind before choosing the factor

Let D be the number of original directions, excluding the separate unit. For each of K functions use its two parts. Bind a constant and a first moment for every direction and part, even for the unused entries of the diagonal sum. Include the unweighted total of each part. The number of scalars is 2K(2D+1). With two functions and S+2 directions for output, displacement and row tests, this costs 3392 bytes at S=24.

1. After all these totals and the defining sources, draw t uniformly. For each direction wⱼ and part, use first moment plus t times constant moment. Leave the separate unit unchanged.
2. Draw independent coefficients λ for the unit and rⱼ for the other directions. Write uᵢ=Σⱼ rⱼ wⱼᵢ. Bind one projected histogram at P(xᵢ)=xᵢ(C−xᵢ) with weights λ+(xᵢ+t)uᵢ. Draw the two independent poles only now.
3. Use the same table check and the same two reciprocal equality tests as before. [F2388, F2389, F2392–F2394](../Akita/PairedProduct.lean) bound false acceptance for an invalid field key or a wrong diagonal sum by 2/q+(N+ceil((C+1)/2)−1)²/q². A wrong moment pair determines at most one exceptional t. The independent unit handles invalid keys even if x+t=0. No draw has to be discarded.

## Reduce the occurrence claim

After the [fraction argument](I0216-two-points.md), bind the terminal claims and mix them freshly. Let Aᵢ and Bᵢ be the actual coefficients of the key and numerator. At each Boolean index [F2390](../Akita/PairedProduct.lean) gives

    A P(x) + B [λ+(x+t)u]
      = (x+t) [ A(C+t−x)+B u ] + Bλ−A t(C+t).

Remove the public correction, including masks. Run one ordinary quadratic sumcheck on the two virtual operands. No per-occurrence square, branch or first moment needs a new source commitment. At a terminal point with weights Rᵢ, bind both operand values, check their product and only then mix the values with fresh coefficient z. [F2391–F2392](../Akita/PairedProduct.lean) leave a public sum of Rᵢ(t+z Aᵢ(C+t)) and

    Σᵢ Rᵢ(1−z Aᵢ)xᵢ + Σᵢ Rᵢ z Bᵢ uᵢ.

These have the original two linear forms with new public coefficients. The [physical transposes](I0338-union-terminal.md) or [low terminal](I0335-split-gaps.md) apply subject to their original conditions. Form all products of public coefficients on actual indices. An inactive address can use a zero second operand. Form the first consistently wherever a padding convention affects the new terminal.

## Accounting

For a fixed window of 819584 values without low bits, the late alphabet now has 409792 field entries, or 6556672 raw bytes. The extra quadratic sumcheck still touches the whole occurrence domain. This can be a poor exchange for a large union. The two final operand claims cost a further 1/q in the conditional comparison. The extra rounds, the initial terminal mix, the authenticity of the original weights and masks, the rest of the proof and any retries are outside F2394. The construction trades alphabet size for per-cell arithmetic. No speed claim follows.
