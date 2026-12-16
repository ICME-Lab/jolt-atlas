---
id: I0478
from: [I0001, I0184, I0412, I0425, I0432, I0435, I0457, I0471, I0474, I0476, I0477, F1114, F2694, F3250, F3251, F3252, O0188, O0189, O0190, O0191, E03394, E03395, E03396, E03397, E03398, E03399]
keywords: [Gram iteration, spectral bound, operator norm, quantized weights, activation scaling, registration, Qwen3-0.6B, integer energy, proof-oriented quantization]
---

# Can model registration eliminate the auxiliary energy proof altogether?

The [large input experiment](../observations/O0191-norm-lattice.md) suggested that the largest Q12 energy could be smaller than four field periods. If that is true uniformly, a single bit in the unit of the layer input might keep the full Q12 matrix and remove the need for the second projection or the column code. This requires a tighter registration bound and changes activation arithmetic.

## Certify by repeatedly rounding the Gram matrix

[Delattre et al.](https://proceedings.mlr.press/v202/delattre23a/delattre23a.pdf#page=5) use Gram iteration for spectral bounds. Work with the squared norm and retain a deterministic integer error certificate at every step. Say that r controls W if ‖Wx‖²≤r‖x‖² for all real x. At a leaf take r to be the maximum absolute row sum of G=WWᵀ by [F3251](../Akita/RawHead.lean).

For an internal node let s>0 and round H≈G/s with |Gᵢⱼ−sHᵢⱼ|≤ε at every entry. Recursively find a control b for H and use a nonnegative integer u with b≤u². For any real vector y of length n,

    yᵀGy ≤ s‖y‖‖Hy‖ + ε (Σ |yⱼ|)² ≤ (s u + n ε) ‖y‖².

F3269–F3271 prove that s u+n ε controls W. Keep the smallest bound verified at any depth. The recurrence needs no numerical eigenvalue or unproved residual precision assumption. At the tested dimensions n=128, round to the nearest multiple of a power of two s with |Hᵢⱼ|≤2²². The whole absolute product sum of a row dot for the next Gram is at most 2⁵¹. Use ε=floor(s/2). Round each subsequent radius upward with an integer square root. Registration must use the true initial G. Charge this work once under model reuse or include it in each request otherwise.

## Move the precision choice to Y

Use the [single remainder](I0471-small-norm.md) with 2u in place of 64 for an integer 16≤u≤32. This u is now the desired input radius, independent of the auxiliary bound variable above. Keep the Q10 hidden gain g and replace the scalar both in the nonadjacent coefficient and in the high-part correction. The ideal real input is diag(g)t with t=2uX/√(4ΣX²+4295). Then ‖t‖≤u. Multiplying by the same signed low and high state split keeps the absolute local error below two units under the same mass-five assumption. Thus Y=diag(g)t−e with ‖e‖≤64.

Let A and B be integer upper bounds on the operator norms of W diag(g) and W respectively from the iteration. By F3272 use

    ‖WY‖ ≤ u A + 64 B,       b=128u,
    R = ‖WY‖² + 4295 b²/32.

Select the greatest u in the tested set with the certified R below P on all query and key heads in a layer. Keep the original Q12 W. The [row table](I0476-head-cells.md) already handles this whole interval. Changing the scalar after rounding Y would not implement this rule.

## The value branch must follow

For V a dyadic half shift with b=2048 uses the original Q12 V weights and one smaller shift. With b=128u, one alternative is nearest division by b itself. To share the prime alphabet, instead register the BF16 V projection weights at scale 65437·32/(m u) and round mWᵥY/65437. This changes weight codes and may increase the cost of the signed matrix. The rotational branch keeps the original projection grid. The MLP input and final normalization have independent scales.

[The model screen](../observations/O0192-gram-cap.md) prices the arithmetic headroom. [Lean](../Akita/GramCap.lean) and [the axiom report](../../bench/akita-opening-chain/results/gram-cap/axioms.log) cover the real-valued propagation and rounding allowance. The registered integers and normalization hypotheses need independent validation for each model. Full inference quality and proof timing remain open.
