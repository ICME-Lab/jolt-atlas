---
id: I0404
from: [I0038, I0053, I0170, I0230, I0234, I0306, I0310, I0311, I0312, I0380, I0382, I0392, I0402, I0403, F0946, F2155, F2180, F2188, F2611, F2701, F2707, O0132, O0133, E02805]
keywords: [affine quantization, block scales, FP8, zero point, sumcheck, common columns, exact matrix product]
---

# Can different quantization formats share a terminal reading?

Let i,t,g,j index output row, token, group and lane in a group. Consider a product over an exact field after selecting integer units and clearing the required denominators. Assume the same activation scale over all lanes of a token and group and the same weight scale and bias over all lanes of a row and group.

    Wᵢgj = sᵢg Zᵢgj + bᵢg,     Xₜgj = aₜg Vₜgj,     Yᵢₜ = Σgj Wᵢgj Xₜgj.

Bind all data determining these arrays including dynamic scaling and every required residue, and fix the output claim. Draw independent outer masks u,v. Then

    uᵀ Y v = Σgj A(g,j) B(g,j),
    A(g,j) = Σᵢ uᵢ (sᵢg Zᵢgj+bᵢg),    B(g,j) = Σₜ vₜ aₜg Vₜgj.

The [fixed-discrepancy test](I0170-reciprocals.md) costs at most 2/q with uniform independent vectors over a field of size q. This excludes sumcheck, openings and all remaining checks. Padding needs a specified zero rule, particularly on an affine group with a nonzero bias.

## Order of reductions

1. Use a quadratic sumcheck over g,j with the multilinear extensions of the two projected arrays. Obtain a group mask h and lane mask l at the common terminal. The left read is

       Σgi h_g uᵢ (sᵢg Σⱼ lⱼ Zᵢgj + bᵢg Σⱼ lⱼ).

   Use the same equation for the right read with zero bias. An ordinary complete equality mask sums to one. For partial groups and other masks retain its actual mass.
2. Only scale-by-payload products on the outer and group axes remain. Reduce those separately, or share a later point where their shapes and ordering permit it. A common lane vector survives arbitrary variation of s across groups. It can be reused across layers if their challenge order is compatible. A common token projection of activations alone does not have this property.
3. If s depends on a block of output rows and u splits across row block and row within block, contract the two low axes together before the scale multiplication. F2712 states this case. An independent full row mask need not split. If equality weights replace the uniform row mask, recompute the error bound.

## The two concrete examples

- For the [MLX affine conversion](../observations/O0132-qwen-targets.md) take a 64-lane code in [0,15]. Move eight times the scale into the bias and use [−8,7]. One group sum of the activation suffices across all output rows. For the [digit image](I0306-digit-axis.md) a deterministic example uses radix 64, one signed weight digit and eleven public digits per field component. The bound 64·8·32=16384 fits. Sixteen lanes suffice for the convolution. Whether an eight-lane layout wins is a separate question.
- For the [Qwen4 FP8 block](../observations/O0132-qwen-targets.md) take 128 lanes, zero bias and a row scale shared over 128 rows, only where the format applies. Factor out the 2⁻⁹ element unit on each side. Before scales the magnitude of an exact tile dot is at most 128·229376²=6734508720128. The [eight forms](I0402-fp8-mask.md) and [fixed-mask encoding](I0403-mask-translation.md) handle a common 128-wide public terminal on the model side. They do not by themselves prove correct conversion of activations, scale selection or saturation. An FP8 inference path with a specified order of floating operations requires the corresponding rounding checks. A bias, clamp or scale change between partial sums cannot be dropped.
- Use [independent panel folds](I0380-panel-product.md) only where the decoder commutes with those actions. In an MoE, prove which token-expert rows exist. A dense projection cannot assume the missing routed pairs were actually evaluated.

The construction avoids a separate commitment to every expanded scaled integer weight. Computing A in the first reduction can still require visiting all Z. Moving a public group-specific vector earlier may require new registration blocks or many distinct selectors by [I0312](I0312-shared-fibers.md). Include the row scales, their authentication, digit images and the reductions when pricing a saving.

See [F2709–F2713](../Akita/GroupScales.lean) and [axiom inspection](../../bench/akita-opening-chain/results/group-scales/axioms.log).
