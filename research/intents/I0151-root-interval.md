---
id: I0151
from: [I0001, I0109, I0143, I0146, I0147, I0148, I0150, F0058, F0332, F0674, F0676, F0682, F0706, O0002, O0014]
keywords: [RMSNorm, integer square root, interval encoding, sum of squares, R16, scale recovery, virtual slack, QK normalization]
---

# Can the verifier recover the exact QK multiplier from a short interval label?

[O0014](../observations/O0014-attention-cost.md) identifies a large public field in the full attention proof. The established [FlashProve norm row](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L544-L568) and [QWEN3S13 circuit](../../bench/akita-opening-chain/src/segment/qwen/circuit.rs#L628-L656) check lower and upper distances to prove integer square roots. [I0147](I0147-residual-product.md) checks row energy using a quadratic term at the end of a range product. The present question is how little a public verifier needs to learn to recover the same scale while preserving those checks.

## A single invertible label for two pieces of information

Write S=Σ xⱼ², h=⌊√(aS+4295)⌋, B=65536, W=aB and k=⌊S/B⌋. Q10 uses a=32 for Q and K, a=4 for residual normalization. Send c=h+k. The verifier computes

    h = ⌊√((W/2)²+W(c+1)+4295)⌋ − W/2
    k = c−h.

Indeed h²+Wh ≤ W(c+1)+4295 < (h+1)²+W(h+1). This recovers the integer root and hence exactly the multiplier ⌊(2³¹+h)/(2h)⌋. It does not recover S in general. For each c take the intersection

    L = max(kB, ⌈(h²−4295)/a⌉, 0)
    R = min(kB+B−1, ⌊((h+1)²−4296)/a⌋, Smax).

Reject invalid encodings or empty intervals. Check S−L and R−S in R16 with S the actual sum of squares. Conversely both are small when the label is correct. Work in this order to justify the scaled byte check. First constrain signed inputs, then bound S as an integer, lift both distances, recover the root and finally apply [F0706](../Akita/Winner.lean) and the normalization rounding lemma.

## Cost to test

A row needs one short public label and two virtual values, without an energy commitment. A common product tree asks for linear combinations of S−L and R−S. Combine the resulting coefficient of S with the same sum of squares in the final reduction. Check spare slots and the aggregate product degree explicitly. Use a canonical escape for large c. Test actual requests including small values and dummy rows. Compare against raw transmission and standard lossless compression, including the extra product bytes and verification work. The scale and some information about S are still public.

## Result

[The verified interval identities](../Akita/RootInterval.lean) cover both a=4 and a=32 under their assumptions. The [implemented mode](../../bench/akita-opening-chain/research/qwen-fold/qa_interval.rs) uses a=32 for Q and K. It accepted [eight whole requests](../../bench/akita-opening-chain/results/interval/compare.csv). [O0015](../observations/O0015-interval-transport.md) quantifies the savings after applying the same lossless codec to both versions. The a=4 residual variant remains a separate choice. Neither the security error for the entire protocol nor a benefit in GPU time follows from the interval identities.
