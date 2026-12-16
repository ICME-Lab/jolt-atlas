---
id: I0435
from: [I0001, I0149, I0150, I0286, I0327, I0328, I0406, I0414, I0426, I0432, I0434, F0058, F0159, F0160, F0694, O0154, E00049, E00052, E00053, E03020, E03023, E03025]
keywords: [log partition, attention, dyadic interpolation, exact mass, softmax, fused output projection, accumulator, Akita]
---

# Can a common mass remove all intermediate attention rounding proofs?

The [old Q10 comparison](I0149-causal-reads.md) preserved two rounding steps. Change the integer function. Apply the output matrix to unrounded, equally scaled attention values and round once per projected coordinate. This requires a common scale across the contributing heads or a proof-friendly conversion. Make the scale part of the probability rule and compare quality to the original checkpoint. The [g26 version](../observations/O0154-grid-transfer.md) with [variable mass](I0414-mass-grid.md) supplies one control.

## A threshold with two uses

Reuse the smallest passing shift of [Atlas](../../crates/atlas-trace/src/semantics/softmax.rs) and the [design alternatives](../../specs/log-partition-softmax.md). Earlier work also includes [zkLLM](https://arxiv.org/html/2404.16109v1), [integer dyadic arithmetic](https://openaccess.thecvf.com/content/ICCV2023/papers/Li_I-ViT_Integer-only_Quantization_for_Efficient_Vision_Transformer_Inference_ICCV_2023_paper.pdf) and [quantization with interpolation during training](https://arxiv.org/html/2609.33591v1). Here both adjacent mass columns contribute directly to a deterministic post-training rule.

For one live row with integer logits sⱼ, choose a fixed dyadic total R and dyadic interpolation factor K dividing R. Put A=R/K. Register an integer table e(g) obtained by rounding A exp(−g/τ) to nearest at each nonnegative integer g. Register a predecessor column f(g)=e(g−1) at positive addresses, with f(0)=A+1. Pin all entries. For analysis τ=64√128 (26/16)² as in g26. Use a nonempty visible row and a fixed visible anchor a, here the diagonal.

Take the smallest integer c≥max s with Z=Σ e(c−sⱼ)≤A and let Y=Σ f(c−sⱼ). Then Z≤A<Y, including the case c=max s. For uniqueness extend e to negative arguments by A+1. This is a nonincreasing function and the adjacent rule has a unique passing boundary by F2957. A zero plateau gives existence. Require every gap in the public table. An honest input exceeding its alphabet needs additional treatment. In a field proof lift pairwise differences using a bound on the score spread plus the table diameter below the characteristic. Fix one gap, recover c from its score and check every other score against it. This avoids an attaining-index witness.

    k = floor(K(A−Z)/(Y−Z))
    d = K(A−Z) − k(Y−Z)
    wⱼ = (K−k)e(c−sⱼ) + k f(c−sⱼ) + d [j=a].

F2958–F2959 give 0≤k<K, 0≤d<Y−Z and nonnegative weights summing exactly to R. K=1 always chooses k=0. Every constant value is preserved exactly. Large changes in a single low-weight position can matter even if the total is exact.

## An error budget before model evaluation

Write p for the exact softmax at the supplied integer logits. The two unrounded exponential columns are positive multiples of p when c>max s. At equality k=d=0 because Z=A, so the sentinel never contributes. With L the corresponding combination of the exact column totals, rounding gives |wⱼ−L pⱼ|≤K/2+d[j=a]. F2960–F2961 yield total variation at most n/(2A)+d/R for n visible keys. This bounds a change in the unrounded average by the span of that coordinate times the same factor. It does not include score quantization, cancellation across heads, subsequent rounding or generation.

Put ρ=exp(1/τ). When c>max s, Y≤ρZ+(ρ+1)n/2 and hence

    TV ≤ nK/(2R) + (ρ−1)/K + (ρ+1)n/(2R).

The same inequality holds at c=max s because d=0. The first two terms balance at K=√(2R(ρ−1)/n) before restricting K to allowed powers. For n=1024 and g26 the minimizing dyadic factors for R=2²⁰, 2²⁴ and 2²⁸ are respectively 1, 4 and 16. The respective bounds are about 0.0019883, 0.0003140 and 0.0000671. At R=2²⁸ the K=1 bound is about 0.0005289. These are worst-case bounds on an individual row. They give no reason to select a winner on a downstream task without measurement.

An alternative keeps A=R and uses P phase columns at c−b/P for b from 0 through P−1. Require the passing mass and strictly larger preceding mass a single substep earlier. At a negative gap use the sentinel. This trades the large K term for additional [function directions](I0426-unit-columns.md), coefficient checks and table work.

## One rounding after the matrix

Let o index an output coordinate, h a query head and b a within-head value channel. For Q12 matrix weights W define

    Lᵢₒ = Σₕ Σ_b Wₒₕ_b Σⱼ wᵢₕⱼ Vₕⱼ_b
    yᵢₒ = floor((Lᵢₒ + R·2048)/(R·4096)).

Given a read of L with row and column factors α and β, first contract W with β. Contract V against that vector once per physical channel direction. F2962 moves the (K−k) and k factors into the two lookup directions. The anchor is an explicit diagonal term. Check the claimed Z and Y using fresh row weights with e and f respectively. Use the [weighted table](I0286-affine-lookup.md) with a constant membership direction. After subtracting the diagonal, combine the two random row checks and the projected claim into one required sum Σ(W₀ e + W₁ f). Have the prover supply the first diagonal total now. Determine the second by subtraction and bind both off-diagonal totals. The two unit-direction totals follow from the public row claims. Only then draw the coefficients that define the single late histogram. The two columns use the same gap key. Charge the threshold proof, projected weight read, all totals and the opening. A dense virtual L is never needed as a committed integer array in this reduction.

If |Vₕⱼ_b|≤mₕ_b, F2963 bounds the magnitude by R times Σₕ,b |Wₒₕ_b| mₕ_b. Prove the value limits or check them on public inputs before using this lift. At magnitude ≤2⁶², F2964–F2965 recover the signed rounding from the field equation, the bounded result and the exact remainder. They assume |y|≤2²² for R=2²⁸ and |y|≤2²³ for R=2²⁰. A proof must establish that each residual is in the indicated interval.

For 2048 value coordinates, 1024 outputs and Q12 matrix weights, [I0414](I0414-mass-grid.md) uses two 16-bit tests per value plus a 12-bit final projection remainder. This totals 5120 scalar tests per position and layer before row overhead. With R=2²⁸ use 16+16+8 bits at the final output, or 3072 tests. With R=2²⁰ use 16+16, or 2048 tests. A low digit can be a virtual expression when upper digits are bound. Registering a different grid for W changes this comparison. The saved value array, upper digits, mask, two threshold reads, row advice, wider products, actual Akita shapes and end-to-end answer quality must all be included before drawing a speed conclusion.

[Lean proofs](../Akita/CommonMass.lean) and [axioms](../../bench/akita-opening-chain/results/common-mass/axioms.log) cover the threshold uniqueness, integer interpolation, conditional variation, projection rearrangement and bounded signed lifts. They do not verify an approximation to the real exponential or a composed inference protocol.
