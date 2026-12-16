---
id: I0523
from: [I0001, I0393, I0404, I0432, I0435, I0439, I0443, I0444, I0457, I0458, I0474, I0481, I0508, I0516, I0520, I0521, I0522, F2963, F3018, F3020, F3021, F3039, F3126, F3128, F3197, F3507, F3516, O0165, O0169, O0170, O0177, O0178, O0213, O0234, E03277, E03627, E03672, E03678, E03679, E03681, E03683, E03684, E03685]
keywords: [gain folding, BF16, Qwen3-0.6B, exact prefix, uncapped SwiGLU, asymmetric lift, product Gram, integer envelope]
---

# Can every residual update share one fine prefix without clipping the virtual FFN?

The [common mass](I0435-common-mass.md) at 2²⁰ with rounded V and Q12 O and the [virtual v16 FFN](I0443-virtual-swiglu.md) both round at 2³². Feed their raw updates into one prefix. Each [discrete normalization](I0521-discrete-radius.md) now reads that prefix directly. Test a lower mass too. Changes to the integer function need [quality comparison](I0432-quality-time.md).

## Units

Represent the original Q10 skip in units scaled by D=2^(12+p) for attention mass 2^p. At every stage normalize using E=4295D²/4 and R=32·2^h for a registered h. Keep the short direction H with S=‖H‖²≤L² and L=R+16+ceil(R/16384). This is an explicit guard, supported for internal crossings by the [direction bound](I0522-radius-ladder.md). Also test the general d²S budget. Q/K head normalization and phase remain separate.

For a projection with output exponent v before any further division, multiply each BF16 input column by its original BF16 gain. Scale by 2^(v−h). Use a registered power of two per column to allow signed int16 storage where rounding directly would overflow. Multiply the column by the same power after reading the short code. The [diagonal identity](I0443-virtual-swiglu.md) permits moving this power onto H in the projected relation. The coefficients of different matrices need not agree. Authenticate them together with the codes.

- Use v=26 for Q, K, V and ordinary Up. Rounding by 2¹⁶ gives Q10. Use v=24 for ordinary Gate to obtain Q8 the same way.
- Ordinary FFN rounds the Q8 activation times rounded Up by 2⁸. Multiply the Q12 Down accumulator by 2^p for the common prefix.
- Virtual FFN takes the raw Up with v bits, the activation with f bits and Q12 Down. It matches the same prefix when v+f+2=12+p. Gate can have a separate exponent g. Apply SiLU to the signed nearest address at scale 2^f with zero and identity tails. Require the integer label magnitude to be at most the magnitude of that address. No fixed positive cap is needed for the calculation below.
- Keep the original Q10 embedding E₀ and Q10 final gain γ. For the output projection form E₀ diag(γ)H and divide by 2^(10+h) to get Q10 logits. Register only one tied embedding.

## Integer certificate

Compute the projection bounds from L and the registered column norms by [F3020](../Akita/VirtualSwiGLU.lean). For O apply [F2963](../Akita/CommonMass.lean) to the rounded value bounds including replication across query heads. For Down first use the product of individual absolute bounds. Only rows with inadequate headroom require another calculation.

For one Down row with absolute weights wⱼ let Uⱼ,Gⱼ be the raw Up and Gate products from the same H. Form upper bounds Bᵤ,B_g on Σwⱼ|Uⱼ|, Σwⱼ|Gⱼ|. Let

    Wᵢⱼ ≥ |⟨uᵢ,uⱼ⟩⟨gᵢ,gⱼ⟩|
    P₀ = floor √(L⁴ wᵀWw).

The [mixed Gram](I0457-ffn-gram.md) gives Σwⱼ|UⱼGⱼ|≤P₀. With q=2^(g−f), the virtual bound for the unshifted Down sum is

    floor((P₀+floor(q/2)Bᵤ)/q).

For the ordinary case account for three roundings. Its bound prior to multiplying by 2^p is

    floor((P₀+32768(Bᵤ+B_g)+(2³⁰+2³⁹)Σwⱼ)/2⁴⁰).

These inequalities are independent of the signs of the Down row and the gate output. All intermediate matrix calculations and coefficient rounding must be safe. See [F3517–F3521](../Akita/FoldedPrefix.lean).

## Why the larger bound suffices

Recover the current integer X* from H and the certified interval. With d≤2⁴⁸ and d²S≤2¹¹⁶ the bound |X*|≤2⁵⁹ follows without identifying it with a field expression. The previous exact prefix Y has the same bound. Require that the true update N, including any unit change, has magnitude at most P−2⁶⁰−1 for P=2⁶⁴−59. The equation N=X*−Y modulo P lifts exactly since |X*−Y|≤2⁶⁰. Thus |N| may exceed the symmetric machine threshold in this test. [F3522–F3523](../Akita/FoldedPrefix.lean) and the [axiom audit](../../bench/akita-opening-chain/results/folded-prefix/axioms.log) cover the deduction. It still requires authenticated updates, initial conditions, model values, all interval digits, the checked energy and support before evaluating any nonlinear predicate. A bound for the field relation does not authorize signed 64-bit execution of every update.

[All ten registrations](../observations/O0235-folded-prefix.md) meet the field condition at every output. One output of layer 27 still needs special care in signed execution at p=20. Recompute the actual full trajectories with checked machine operations.

The [chronological terminal](I0529-prefix-terminal.md) uses one suffix weight per update after checking all short coordinates at the same time and channel point. It removes the long prefix message under the indicated hypotheses. Charge both update proofs and the remaining residual digits.

The [complete trajectory comparison](../observations/O0243-prefix-history.md) gives slightly lower BF16-relative KL on this reused panel for the exact carry than for both alternative carries at p=20. Lowering p to 16 or 14 with the ordinary rounded FFN kept that fit while reducing the residual width. Keep the p=16 procedure as a simple reference when changing the FFN and V/O products.
