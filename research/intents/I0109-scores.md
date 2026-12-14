---
id: I0109
from: [I0079, I0082, I0089, I0094, I0098, I0104, I0106, I0107, F0058, F0160, F0175, F0186, F0253, F0284, F0305]
keywords: [attention scores, causal prefix sums, QK, integer normalization, positional rotation, soundness, RMSNorm, RoPE, sum of squares]
---

# What can we send in place of Q and K for short inputs?

Even further shrinking the shared opening in the [two-request experiment](I0106-pair.md) leaves 18,470,272 bytes of public auxiliary values. Consider how much work shifts to the prover when we omit particular values. The verifier in this experiment recomputes weighted averages from public V. We target integer inference per request and preserve attention semantics and the response token selection rule.

## Comparison with known methods

- We checked [FlashProve’s sources](https://github.com/anthropics/FlashProve/blob/main/PUBLISHED-WORKS.md) and [attention verification](https://github.com/anthropics/FlashProve/blob/main/verifier/src/vf_attention_check.h). It checks a position attaining the maximum and nonnegativity of all gaps, reads table values and divides the weighted sum only once at the end. [Sable §§6.3–6.4](https://arxiv.org/pdf/2611.14083#page=19) check selected keys and reconstruct scores by computation. They commit exponential table outputs in causal tiles. This is the comparison point for long sequences where publishing scores grows quadratically.
- Exponential decomposition in [zkLLM §5](https://hongyanz.github.io/publications/CCS_zkLLM.pdf#page=7) and rounding integration in [zkGPT §§5.2–5.3](https://www.usenix.org/system/files/usenixsecurity25-qu-zkgpt.pdf#page=10) adjust numerical error and proof cost respectively. Agreement at each stage with the chosen integer operations requires separate checking.
- The [SageAttention implementation](https://github.com/thu-ml/SageAttention/blob/main/sageattention/core.py#L259-L260) subtracts a common mean from every key. Here we choose the first key as reference. It is always in the causal mask and needs no mean rounding.
- We consulted causal prefix sums in [Katharopoulos et al. §3.3](https://proceedings.mlr.press/v119/katharopoulos20a/katharopoulos20a.pdf#page=4) and product checks in [Thaler §4.4](https://people.cs.georgetown.edu/jthaler/ProofsArgsAndZK.pdf#page=46). Accumulate only the linear combination for verification. Inference softmax keeps the original integer table.

## Changing public values

Let qᵢ, kⱼ be the vectors after rounding, normalization and positional rotation in the [current integer verifier](../../bench/akita-opening-chain/research/qwen-fold/response.rs). For row i of each head, send only the following for j=1,…,i.

`Dᵢⱼ = qᵢ · (kⱼ−k₀)`

Set Dᵢ₀=0. Integer differences between the maximum and each score stay unchanged. Results agree through flooring the difference divided by 2²⁰, saturating at 4,095, looking up the exponential and computing the rounded output from numerator and denominator. The first row needs only V. With signed 24-bit Q and K and head width 128, |D| < 2⁵⁴. Imposing this restriction on received integers too makes any two candidates representing the same prime field element identical. We used seven signed bytes. See [F0323–F0327 in Lean](../Akita/ScoreBridge.lean).

See the [reproduction calculation](../../bench/akita-opening-chain/research/qwen-fold/bridges.py) and [results](../../bench/akita-opening-chain/results/qwen3-fold/bridges.csv). The public values of the two cases in the [verification archive](../../bench/akita-opening-chain/results/qwen3-fold/mlp.tar.xz) are identical across rows, aligned and pair. The table excludes additional messages proving nonlinear operations.

|Public data, bytes|Japanese T=26|English T=27|
|---|---:|---:|
|Current auxiliary total|9,059,096|9,411,176|
|Of which embeddings and winners|53,292|55,332|
|Of which Q and K|4,529,776|4,707,392|
|Of which V, O, down|4,476,028|4,648,452|
|Replacement score differences|1,019,200|1,100,736|
|Optional sums of squares for normalization|139,776|145,152|
|Replacement auxiliary values including sums of squares|5,688,296|5,949,672|
|Current auxiliary values compressed with zlib|7,709,623|8,013,171|
|Replacement auxiliary values compressed identically|4,477,127|4,669,131|

Q and K account for 50.01% of auxiliary values across both requests. Switching to differences alone saves 38.53%, or 36.99% including the sums of squares below. The lossless compression control checked decompression per request using zlib 1.2.12 at level 6. Comparing compressed data gives a 41.83% reduction. Maximum absolute score differences were 310,717,924 and 345,979,661. This does not establish that 32 bits suffice for every input.

- Across 28 layers × 16 heads × two requests, all table indices, exponentials and 3,039,232 attention outputs matched. A control fixed each layer’s original inputs, skipped rounding at normalization and rounded only once after rotation. Counting shared keys once, this changed 448,341 Q/K components, 1,823 indices, 449 weights and 41,915 outputs. The experiment gives no frequency for token sequence changes.
- Differences take 56T(T−1) bytes per layer. Against two-byte Q,K at 6,144T bytes, differences are smaller for T≤110. Including sums of squares for 24 heads at 192T bytes lowers this to T≤107. At T=1,024 differences alone cost 1,642,561,536 bytes across all 28 layers. We exclude this approach for long text. See [F0326 and F0336](../Akita/ScoreBridge.lean).

## Conditions for avoiding repeated expensive products in the difference check

One side’s verifier receives D. After fixing the error matrix, draw independent coefficients aᵢ uniformly from the field for each row combining layer, head and query position, and independent coefficients bⱼ for shared key positions. Set errors outside the causal region and in the first column to 0. For this check alone the probability of missing a nonzero error is at most 2/q, where q is the field size. Draw the two random vectors independently. Do not reuse one vector for both axes. Replacing these coefficients with weights of a few equality polynomials would invalidate the same degree argument.

For a fixed layer and head the check takes the form

`Σᵢ aᵢ Σⱼ≤ᵢ bⱼ Dᵢⱼ = Σᵢ,ₕ aᵢ qᵢₕ Pᵢₕ,   Pᵢₕ = Σⱼ≤ᵢ bⱼ (kⱼₕ−k₀ₕ)`

Here h indexes components within a head. The right side needs O(Td) vector multiply-adds for head width d. The left side still reads O(T²) public values, and trace generation and weighted averaging of V remain. If the terminal sumcheck coefficients for rows and components of P are uᵢ,vₕ, then

`wⱼ = bⱼ Σᵢ≥ⱼ uᵢ,   Σᵢ,ₕ uᵢ vₕ Pᵢₕ = Σⱼ,ₕ (wⱼ−[j=0]Σₗwₗ) vₕ kⱼₕ`.

Thus P needs no separate commitment and yields a linear claim on original K. The right side need not be a single point directly openable by Akita. Costs of extra reduction, required extension field tables and drawing public coefficients remain unmeasured. [F0328–F0330](../Akita/ScoreBridge.lean) prove the identities for general masks. The reproducible integer comparison checked both equations with fixed signs for all 896 heads.

## Additional integer relations to prove

Use the [original remainder](I0079-packed.md). Let x be the value after projection and 10-bit rounding, y after normalization and z after rotation. Restrict the sum of squares U of each 128 components to 0…2⁵³ and publish it so the verifier can compute root = ⌊√(32U+4295)⌋ and s = ⌊(2³¹+root)/(2root)⌋ in integers. Each component satisfies

`x g s + 2²³ = 2²⁴ y + r,   R y + 8 = 16 z + t`

Here g is the registered gain and R a Q4 matrix acting on two components. Require 0≤r<2²⁴, 0≤t<16 and signed 24-bit x,y,z. Absolute gain is at most 98,816, s≤16,519,105 and absolute positional rotation coefficients at most 16. These conditions lift the sum of squares, normalization and rotation equalities from the prime field to integers. In particular, a simple bound on the normalization numerator exceeds half the modulus, so we bounded the difference between the two sides directly.

Proving remainder ranges and sums of squares alone is insufficient. With projection result 0 and remainder 0, x=1/2 satisfies 1024x=512 in the field. Four such components with all others 0 give U=1 and the same root=65 as the correct U=0. A separate condition must bind the quotient to an integer. See [F0331–F0334](../Akita/ScoreBridge.lean).

Simply adding eight digits each for x,y,z, eight for r and two for t gives 34 digits per component. Avoid double-counting the four existing projection digits. Additional tables require 76,038,144 cells for Japanese and 78,962,688 for English. Packed at three bits they total 55.43 MiB. Rounding each up separately to multiples of 2²⁴ cells gives five tables each and 60 MiB total. This design removes 6,832,304 bytes of public values in total. Stored data, delivery volume and proof memory are distinct metrics. These figures measure neither runtime nor peak usage.

Even simply adding 2/q to the per-request 255/q used in [I0106](I0106-pair.md) exceeds 2⁻¹²⁰. [F0335](../Akita/ScoreBridge.lean) confirms this calculation. Composition of openings and integer checks remains unproved. We kept current verification and did not build a verifier accepting differences alone. The question worth investigating is when the y table can be omitted without changing rounding results.
