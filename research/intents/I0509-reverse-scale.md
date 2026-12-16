---
id: I0509
from: [I0001, I0146, I0147, I0268, I0327, I0432, I0470, I0471, I0478, I0498, I0501, I0504, I0505, I0507, I0508, F1749, F1750, F3224, F3225, F3226, F3231, F3272, F3376, F3390, F3392, F3393, F3429, O0188, O0211, O0216, O0218, O0219, E03349, E03351, E03353, E03586, E03587, E03588, E03592]
keywords: [reverse scale, integer RMSNorm, adaptive divisor, rank one, gain, shifted interval, Euclidean budget, virtual remainder]
---

# Can a row-dependent denominator remove both a gain table and the canonical state split?

The [old normalization](I0471-small-norm.md) chose a fixed prime denominator and approximated a real coefficient separately at many gains or powers of two. The [loose bound on Y](I0508-guarded-update.md) permits any denominator up to 2²⁴ for this numerator budget. Exploit that freedom to round the denominator after selecting a separable numerator. Preserve a single common 16-bit remainder table by a displacement, inspired by the [score repair](I0498-plateau-repair.md). These choices define a new integer procedure. They preserve neither every previous normalized integer nor necessarily every task answer.

## Arithmetic on one certified input row

Let X denote the recomposed signed state, S=ΣX²≤2⁵⁶, d=4S+4295, v=2u for 16≤u≤32, t=√d/v and B=65536. Use the original integer gains g with |g|≤196608. The reference is Vⱼ=Xⱼgⱼ/t. The code uses integer roots only.

    a = 1+isqrt(floor(((Bv)²−1)/d))
    q = floor((isqrt(floor((2ad)²/(v²d)))+1)/2)
    Nⱼ = a Xⱼ gⱼ
    Yⱼ = floor((Nⱼ+floor(q/2))/q).

Thus a is the least positive integer with at≥B. Then q is nearest to at, with ties upward. In particular B≤q. For a≥2, (a−1)t<B implies at<2B. For a=1, t<2²⁴+1/2 since d≤2⁵⁸+4295 and v≥32. This proves q≤2²⁴. The product aᵢgⱼ at a public terminal requires just one row and one column contraction by [F3231](../Akita/SmallNorm.lean).

Since √S/t≤u, the row norm of N−qV is at most u·196608/2≤48q. Each |Nⱼ|≤q(32·196608+48) follows before inspecting any claimed output. For a checked remainder and a preliminarily bounded |Y|<2²⁷, [F3429](../Akita/GuardedUpdate.lean) forces the correct quotient even at an even or composite q. Rounding adds at most √1024/2=16 in norm. The result retains the 64-unit error budget for [registered Gram bounds](I0478-gram-cap.md) where their other hypotheses hold. This bound concerns one row at its own input. It gives no guarantee on subsequent changes to logits.

## A single virtual label

Let r=N+floor(q/2)−qY. For each channel bind a public index 0≤j≤floor((q−1)/B). Subtract min(Bj,q−B) from r and require the result in [0,B). Every choice passing the test forces the original integer r in [0,q), while taking j=floor(r/B) covers every such integer. The field check uses the reconstructed integer from label and shift before the modular lift. A different valid index cannot change Y. In particular there are no index bits at q=B. The indices, rows and terminal corrections must be fixed before membership challenges. Price disclosure and verification of the shifts. A private representation needs separate authentication.

[F3430–F3435](../Akita/ReverseScale.lean) prove the scaling law, denominator ceiling, image and conditional error implications. See the [axiom report](../../bench/akita-opening-chain/results/reverse-scale/axioms.log).

## Pay for exceptional energy instead

For a uniform slope error allowance e use q=max(B,ceil(e√S/48)). Construct A at that q by [dense or signed-digit rounding](I0471-small-norm.md) and take Nⱼ=AⱼXⱼ on every row. At e=20495/40960 or 5/2 this yields ‖N−qV‖≤48q. Even at 2⁵⁶ the larger allowance needs at most ceil(5·2²⁸/96)=13981014, within the same cap. A mixed rule uses nonadjacent slopes at q=B when allowed and the dense schedule otherwise. Both use X directly, including its public corrections. No part of the arithmetic can depend on a noncanonical physical split. The root, scaling and slope arithmetic must be performed at sufficient precision. Recheck formulas when v differs from 64.

Compare [same-state charges](../observations/O0220-reverse-scale.md), then measure final predictions on complete fixed histories. Evaluate the projection and proof with all required high corrections, endpoints, signed responses and fallback paths.
