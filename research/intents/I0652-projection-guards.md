---
id: I0652
from: [I0053, I0457, I0458, I0579, I0584, I0644, I0647, I0650, O0282, O0313, O0349, O0351, O0353, E04653, E04654]
keywords: [Qwen3-4B-Instruct-2507, integer GEMM, partial sums, signed byte, sparse correction, grouped extrema, high words, Q40]
---

# What must actually be wide in the 4B projection kernels?

Use the [word-scale registration](I0650-word-output.md), with one Q40 pair, unchanged tied embedding, and no changes to the existing integers. Audit all 512-square tiles including the last padded vocabulary rows. Count signed widths and the exact exceptions to a byte, half word or intermediate cut. Include the correction payload where a short coefficient representation is contemplated. A separate storage format can reconstruct the same coefficients while leaving the Akita protocol unchanged. If a new encoding is opened instead, account for authenticating, reducing and verifying every difference.

## Down

A model-only absolute upper bound permits int64 at every output. To use one exact binary64 product the sum of any subset of products must fit 53 magnitude bits. Consider the sufficient test for a group T of outputs with input x.

    Pⱼ = max(0, max_{i in T} Dᵢⱼ)
    Nⱼ = max(0, max_{i in T} −Dᵢⱼ)
    B₊ = Σ (xⱼ⁺ Pⱼ + xⱼ⁻ Nⱼ)
    B₋ = Σ (xⱼ⁺ Nⱼ + xⱼ⁻ Pⱼ)

Here x⁺ and x⁻ are nonnegative magnitudes. Test both bounds, or the less expensive Σ |xⱼ|·max(Pⱼ,Nⱼ), before issuing a whole split. Only a row that fails the initial global norm test needs the sharper one. Compare subset guarantees to actual output maxima. Uncovered rows need a correct fallback even if the rounded result seems to agree.

## Narrowing other live terms

Retain the [wide low](I0647-wide-low.md) and measure the high part by row and by coordinate. Count both how many positions exceed each width and how many nonzero high values actually occur there. A layout supporting full rows avoids independent coordinate selectors. Price the commitment and both complement ranges separately from that selector cost. Require a matching digest at every layer.
