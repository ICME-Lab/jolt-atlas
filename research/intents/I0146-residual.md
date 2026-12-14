---
id: I0146
from: [I0001, I0081, I0109, I0110, I0138, I0141, I0143, I0144, I0145, F0337, F0645, F0655, F0658, F0667, O0002, O0004]
keywords: [residual differences, normalization, integer rounding, sum of squares, field wraparound, LogUp-GKR, RMSNorm, sparse correction]
---

# Can residual differences eliminate both verifier normalization across all layers and two public projections?

Both residual differences are explicit in the O and D keys of [FlashProve §11.2](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L599-L618). For k≤16 the [h=0 rounding form](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L379-L385) needs no stored remainder. The specific question here concerns exact Q10 normalization, sparse high parts and the cost of replacing public values in the Akita proof.

Under the [existing costs](I0143-traffic.md), O and down take about 118 MB at 1,024 positions. Each passes only to the next normalization immediately after addition. Check each as a difference from the preceding hidden state. We also want to avoid having the verifier compute every normalization.

[Sable §5.2](https://arxiv.org/pdf/2611.14083#page=13) selects an exponent and mantissa, looks up the reciprocal square root and folds gain into adjacent weights. [Bits Under ZK-LLM §4](https://arxiv.org/pdf/2609.36437#page=7) discusses the effect of reciprocal square root table precision. Here we preserve the square root, order of multiplication by gain and rounding of the [original integer function](../../bench/akita-opening-chain/research/qwen-fold/block.rs). Check ranges with [LogUp-GKR](https://opencryptology.org/2023/1284). If the verifier may receive one value per row, a reciprocal square root proof becomes unnecessary.

## Row values and field checks

Denote the states by X₀,…,X₅₆. X₀ is the token embedding. X₂ₗ₊₁−X₂ₗ is O and X₂ₗ₊₂−X₂ₗ₊₁ is down. For j=0,…,55, Yⱼ is the normalization output for Xⱼ with registered gain gⱼ. Separately verify the rows of final X₅₆ used for vocabulary computation. Publish each sum of squares Sⱼₜ for j,t and have the verifier perform each of the two existing integer divisions once.

    h = ⌊√(4S+4295)⌋
    σ = ⌊(2³¹+h)/(2h)⌋
    R = X·g·σ + 2²³ − 2²⁴Y

X,Y consist of signed 16-bit low parts and sparse high corrections. A is the unsigned 16-bit quotient of R divided by 256. Check the following four values against the same table.

    X_low+32768, Y_low+32768, A, 256(R−256A)

Comparing the last term directly as a field residue risks wraparound from multiplication by 256. If S is the true sum of squares, the inherent bound |X|≤√S prevents σ and |X| from both being large. The key question is whether this bound and the registered gain exclude all wraparound. An alternative taking A as the low eight bits and virtually dividing out 256 via 256⁻¹ for the high part still requires integrality of A itself.

First check the low parts of X,Y and the range of A, then use the range of X to establish correctness of the sum of squares and derive the integer remainder range from it. Also check whether the bounds on high corrections put consecutive X differences in the original 24-bit range. Connect X₀ to embeddings and X₅₆ to rows used by the final vocabulary computation. The initial weight check needs differences of X contracted with row and time challenges. At the end of the column sumcheck for dot products, it needs Y contracted over time and columns. Fix X,Y commitments before drawing column challenges.

## Recovering integers

Based on [O0005](../observations/O0005-high.md) and [O0007](../observations/O0007-high-difference.md), we imposed a bound of 127 on each high part and each difference of high parts. Under the assumptions of [F0669–F0671](../Akita/Residue.lean), residuals fit in signed 24 bits. Relaxing the high difference to 128 breaks the conclusion because of the difference of the two low parts.

In [F0672–F0678](../Akita/Residue.lean), a sum of squares at most 2⁵⁶ lets us recover an integer equality from the field sum check. We have h at least 2|X| and below 2³¹ by the upper bound on S. Even after rounding the scale, |Xσ|≤2³⁰. Adding the condition |g|≤2¹⁸ lets us recover the original integer rounding including sign from membership of the remainder multiplied by 256 in the table range. Binding the sum of squares first is necessary.

[I0147](I0147-residual-product.md) includes Y₅₆ too. For 1,024 positions the verifier derives scales from 57×1,024 square roots and divisions. The verifier need not square 57×1,024×1,024 components and then multiply by gain and scale again. Separate checks remain for multiplicities, high parts, the initial embedding and, when using vocabulary representatives, the final Y and those representatives.
