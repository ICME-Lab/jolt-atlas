---
id: I0144
from: [I0001, I0081, I0109, I0125, I0138, I0139, I0143, F0475, F0485, O0002, O0003]
keywords: [attention scores, quotient and remainder, causal mask, LogUp-GKR, Logup*, weighted lookup]
---

# Using score quotients to spare the verifier computation over all causal pairs

[FlashProve §11.3](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md#L309-L323) already specifies an attained maximum and the two-sided test for rounded division. H and J below are its remainder and complementary slack. The [WL and WH keys](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md#L430-L457) handle values wider than one word. Our 20-bit shift and measured Q10 bounds require a different check of the score gap.

[FlashProve attention](https://github.com/anthropics/FlashProve/blob/main/verifier/src/vf_attention_check.h) and [Sable §§6.3–6.4](https://arxiv.org/pdf/2611.14083#page=19) establish a maximizing position and check lookups for every difference. Sable computes scores and commits probabilities. Qwen’s existing Q10 integer table ignores the low 20 bits of each difference. Can we avoid directly committing probabilities too? Use the separation of small tables from their inputs in [LogUp-GKR](https://opencryptology.org/2023/1284) and [Logup*](https://opencryptology.org/2025/946).

## Integer conditions

1. For each row t, specify one key j attaining the maximum within the causal mask. Set Mₜ=Qₜ·Kⱼ. Ties are allowed. Merely bounding all scores above by Mₜ is insufficient.
2. For s≤t, bind the quotient Uₜₛ as a short integer with Akita without sending Dₜₛ=Mₜ−Qₜ·Kₛ directly. Check 0≤U<2ᵇ and 0≤D−2²⁰U<2²⁰. Thus U=⌊D/2²⁰⌋. With 24-bit Q,K and width 128, |D|≤2⁵⁴. Rule out field wraparound in integer recovery. Measure across all requests because narrowing b may reduce the set of provable requests.
3. Let e be the registered table, with e(U)=0 for U≥63. The denominator Zₜ=Σₛ e(Uₜₛ) is at least 127. For each coordinate c set Nₜ꜀=Σₛ e(Uₜₛ)Vₛ꜀. Correct rounding of candidate Aₜ꜀ can be expressed as nonnegativity of two integers.

       H = 2N + Z − 2ZA
       J = 2Z − 1 − H

   Check simultaneously that both are at least 0 and below 254T. This covers negative numerators and half-integer boundaries. Merely assuming all quotients are small cannot justify the result.

## Weighted lookup

Let αₜ꜀,βₜ be coefficients of the linear forms in N,Z returned by the H and J range checks. We need

    Σ_{t,s≤t} e(Uₜₛ) (βₜ + Σ_c αₜ꜀ Vₛ꜀)

At a point where coefficients separate as αₜ꜀=aₜ b꜀, project V once per s. Do not silently assume this for a general matrix. The output check must reduce to such a point.

Write wₜₛ for the parenthesized term. Before receiving challenge z, fix Cᵥ=Σ_{U=v} wₜₛ grouped by small table index v and use Σᵥ Cᵥe(v). Check correctness of C via a sum of rational functions.

    Σ_{t,s≤t} wₜₛ/(z−Uₜₛ) = Σᵥ Cᵥ/(z−v)

With weighted sums alone, weights may cancel at an invalid index. Check quotient range independently or use fresh randomness preventing cancellation. The remainder also needs a range check. Reject the attempt if a denominator vanishes. Specify the polynomial degree after clearing denominators and the draw order. The quadratic extension field size alone gives no security guarantee.

Evaluating QK at a common point on rectangular axes reduces to one width-128 dot product. Apply the causal mask at Boolean points before multilinear extension. Simply multiplying two evaluations at a point on the triangle including its diagonal generally gives a different value. Compare computation using weights separable over row and column axes and prefix sums against ordinary sumcheck on a rectangle. Include additional witness generation, storage cost and when low-bit values expand into the extension field.

## Actual differences and rounding

See [values for all 4,032 layer-head combinations](../../bench/akita-opening-chain/results/attention/quotient.csv). Nonzero counts for the first three cases matched [I0125](I0125-exact-attention.md). We computed every causal pair including selected key positions, taking one head in one layer as the unit. The quotient for sizing is D div 2²⁰. The rounding residual is the larger of H and J.

|Input|Pairs|Nonzero weights|Maximum D|Quotients at least 512|Maximum rounding residual|Half-integer roundings including negatives|
|---|---:|---:|---:|---:|---:|---:|
|p54|665,280|255,422|451,918,217|0|4,367|8,239|
|p216|10,499,328|2,549,268|586,318,400|13|11,006|28,424|
|p1024|235,110,400|26,836,832|611,137,496|1,049|30,104|124,969|
|pmax|235,110,400|25,436,290|719,894,198|4,875|27,617|125,784|
|wiki00|235,110,400|23,221,575|665,588,432|185|30,000|127,791|
|wiki01|235,110,400|22,218,389|761,179,291|987|31,645|127,916|
|wiki07|235,110,400|23,588,356|674,414,850|277|28,680|129,154|
|wiki16|235,110,400|23,106,071|635,641,127|215|34,913|130,427|
|wiki23|235,110,400|28,884,508|614,520,502|67|27,885|76,138|

Quotients took at most 10 bits in all nine cases. One wiki23 row actually had a tie for the maximum. There is no need to require selecting the smallest key index. Which side includes equality matters in actual output rounding. One candidate encodes nine bits in three signed octal digits and only the 10th bit as a canonical position list. Even limited to causal pairs at 1,024 positions, three digits add 705,331,200 witness cells, or 264,499,200 bytes at three bits each. This requires public correction and cannot by itself check rounding or nonnegativity of every difference. Compare with a [16-bit alternative](I0145-head-check.md) using a smaller table and batching remainder range checks.

[Lean F0645–F0653](../Akita/Quotient.lean) prove integer division and recovery from the prime field, conditions for the specified position to attain the true maximum, rounding including negative numbers and half-integers, weighted table evaluation and contraction of products with a causal mask. Applicability of these identities to every read in the proof is a separate assumption.
