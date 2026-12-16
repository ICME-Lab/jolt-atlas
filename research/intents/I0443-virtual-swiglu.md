---
id: I0443
from: [I0001, I0092, I0094, I0110, I0144, I0180, I0191, I0216, I0261, I0265, I0266, I0326, I0392, I0404, I0406, I0425, I0432, I0436, I0442, O0072, O0111, O0113, O0132, F0058, F1114, F2884, F2962, F2963, F2968, E00386, E00388, E00403, E03115, E03116, E03118, E03119, E03120, E03121, E03123, E03124, E03125]
keywords: [SwiGLU, virtual MLP, feed forward, delayed rounding, weighted lookup, raw gate, activation, RMSNorm, diagonal scaling, Up projection, Akita]
---

# Can the entire expanded width of a gated feed-forward layer stay virtual?

The [earlier deferred MLP](../../bench/qwen_rounding_combinations.py) reduced the number of range rows but made the Down input wider. The [Q10 proof](I0094-mlp.md) encoded Gate, Up and the product, and [Maverick](I0261-gate-intervals.md) used an interval cover for SiLU. Change the integer function to make large intermediates disposable. Test whether a single weighted occurrence can replace all per-neuron witnesses and rescale checks. This removes proposed commitment inputs. It still evaluates the hidden arithmetic and pays for one occurrence per hidden unit.

## Reverse the output read

For a normalized integer row Hᵢ and registered columns Wgⱼ, Wuⱼ, set

    Gᵢⱼ = Hᵢ · Wgⱼ,     Uᵢⱼ = Hᵢ · Wuⱼ,
    Yᵢₖ = Σⱼ Dⱼₖ f(Gᵢⱼ) Uᵢⱼ.

Only the output yᵢₖ=round(Yᵢₖ/S) is rescaled. The full raw gate integer is the address of f, including any desired nonlinear approximation, clipping and label quantization. Use ordinary output residuals or [coupled rounding](I0442-coupled-rounding.md). A terminal of the residual checks asks for Y at separable weights αᵢβₖ independent of the hidden data. Given a fixed direction let Bⱼ=ΣₖDⱼₖβₖ. Before sampling a fresh r, bind C=Σᵢⱼf(Gᵢⱼ). By F3022 the desired test is

    Σᵢₖ αᵢβₖ Yᵢₖ + rC = Σᵢⱼ wᵢⱼ f(Gᵢⱼ),     wᵢⱼ=αᵢUᵢⱼBⱼ+r.

Bind one late histogram accumulating w at each address and a registered list of its labels. Use the [paired fraction test](I0216-two-points.md) and a final inner product against the labels. At a fraction-tree endpoint with row and hidden equality weights p,q, F3023 gives

    Σᵢⱼ pᵢqⱼ wᵢⱼ = r(Σᵢpᵢ)(Σⱼqⱼ)
        + Σₗ (ΣᵢpᵢαᵢHᵢₗ) (ΣⱼqⱼBⱼWuⱼₗ).

Use the same identity with unit directions and r=0 for the address read of G. Do the weighting on the Boolean grid. Multiplication of separately interpolated off-cube values generally fails. In a public-stage experiment the reader can contract the public matrices directly. At a committed model boundary the second inner sum involves the product of a projected Up column and a projected Down row. A further reduction over j and the openings of H, Wg, Wu and D must be charged. Likewise charge shared model precomputation and any late histograms for nonseparable output directions.

## Cancellation and the support

For a missing address, the fiber of size m>0 has aggregate weight equal to a fixed sum plus mr. Below the characteristic F3024 allows at most one exceptional r. If all addresses are present, a false projected claim survives the affine combination with a fixed C at most once by F3025. A single fixed offending fiber suffices, with no union over the observed number of faults. These cases assume the model, all sources fixing the addresses, the alphabet, the residual claim and C are bound before r. The histogram can follow r. The fraction checks require independent poles after the histogram. Apply the [existing missing-key analysis](I0180-slack-weights.md) with the new numerator, account for the two field points, zero factors, reduction error, PCS security and Fiat–Shamir separately. Omit dummy leaves from both the r term and the reported C.

The raw domain can be much larger than the label table. One public option registers a contiguous dense interval and a fixed number of exceptional slots, checking the latter as distinct signed addresses outside the interval with the correct labels. Charge their disclosure. Fix ordinary signed interpretation through the Gate norm bound. For instance take a rounded raw dot in Qp, map it to Qf with the declared tie rule, and use the nearest Qf SiLU table on [−16,16]. Below it return zero and above it return the argument, limited by the registered cap. The whole function is defined even when a proof table is too small. Count such an occurrence as a proof failure or charge an explicit fallback chosen in advance.

## Co-design of units

For a spherical row move the gain of the post-attention RMSNorm into Wg and Wu before rounding the weights. The [diagonal identity](../Akita/VirtualSwiGLU.lean) F3018 includes a separate nonzero multiplier for each input. As an example use a Q10 residual x of width 1024. Set

    d = 1+floor(√(4 Σ xᵢ²+4295)),    r₀ = floor(2^(h+6+s)/d),
    Hᵢ = round(cᵢ xᵢ r₀ / 2^s).

Here cᵢ is a public power of two between 1 and 2^(9−h). The row indexed by i in this display is one token. At s=16 a single ordinary virtual word suffices per normalized component once H and the common reciprocal are fixed. Since d exceeds twice the residual length, d(r₀/2^s)≤64·2^h. Each Hᵢ/cᵢ is within 1/(2cᵢ) of xᵢr₀/2^s. F3019 bounds the Euclidean length of H/c by L=32·2^h+16. Each |Hᵢ|≤16385. The fixed reciprocal, square root and connection of H to the residual still need checks outside a public H experiment.

For a matrix with total dot scale 2^v start from 2^(v−h) times the BF16 weight times its BF16 input gain. Choose a per-column power of two at least cᵢ and sufficient for the rounded code to fit int16. Register that code and the remaining integer multiplier. Equivalently contract H/c with the effective weight (rounded code times the full factor). An integral certificate can clear the cᵢ denominators with their common maximum. The [scale contractions](I0404-group-scales.md) explain why a short public diagonal need not require an expanded witness.

For each Up column let Mⱼ=floor(L ‖Wuⱼ‖₂) for effective weights. With |f|≤A enforce

    A Σⱼ |Dⱼₖ| Mⱼ ≤ 2⁶² for every k.

F3020–F3021 give the integer proof, applicable with a common denominator cleared. Apply the analogous Gate bound to distinguish signed addresses in the field. F2968 handles the restricted output range. At output divisor 2³² the complete signed envelope in [F3026–F3027](I0444-activation-control.md) permits |y|≤2³⁰. All these are isolated [proved facts](../../bench/akita-opening-chain/results/virtual-swiglu/axioms.log), independent of model quality. The actual S for total Up bits v, label bits f, Down bits b and output Q10 is 2^(v+f+b−10).

## Broader scope

A dense or shared expert has the same form. For a routed expert include its selection, routing score and scale in the weights and test those separately. The [two larger Qwen targets](I0392-qwen-targets.md) have different routing and use gated recurrent layers, so one cannot extend the measured Qwen3 result by multiplying by a layer count. The structure also permits other univariate activations. [SPA](https://arxiv.org/abs/2610.32065) keeps the odd term in SiLU and approximates an even correction. [Polynomial approximations for LLMs](https://arxiv.org/abs/2610.00049) motivate alternative gate functions. Replacing the lookup by a polynomial would have to absorb integer growth and demonstrate a favorable accuracy and proof-time tradeoff. The present identities permit an arbitrary exact table instead.

## Current assessment

The earlier cost question in E00386 involved fewer roundings but wider inputs to the final product. In [64 fixed responses](../observations/O0170-swiglu-quality.md) the original g26 arithmetic with only these two roundings removed changes KL by +0.0000092 [−0.0000553,+0.0000872]. The spherical v16 variant adds +0.0005711 [+0.0004749,+0.0006717] against g26 and loses less on the supplied targets in this sample. Keep the two interventions separate. Neither establishes task-level quality.

At the same v16 function a [single activation](I0444-activation-control.md) is the stronger cost control. Both proof variants can omit the expanded Up projection and product. The extra change here removes the activation too, in exchange for a late histogram with extension coefficients. Of the 64 complete requests, 22 exceed the initial 2^20 geometry. Reallocating more slots to the exceptional tail fits all, with a larger disclosure than the 2^21 table. Compare both layouts with the same row pairs. Include witness generation, independent verification and all public data. A gain with trusted layer boundaries would still leave the model openings and inter-layer checks open.

The [generated pilot](../observations/O0171-generated-swiglu.md) gives 150/256 strict hits for v16 and 159/256 for BF16. The paired interval extends to a loss of 8.20 points. A five-point budget remains unresolved. Keep v16 as the fixed arithmetic for isolating the proof mechanism. Separate the rounding change on its own and test the spherical control before attributing this difference.

[O0173](../observations/O0173-swiglu-proof.md) now confirms the isolated effect at identical v16 arithmetic. At 2²¹ the virtual proof reduces mean warm author time by 16.0% and mean peak memory by 51.0%. It increases independent verification by 29.7%. The smaller dictionary gives a similar time ratio and requires about 1.8 MB more public side data. The per-occurrence tree dominates both authors. Reconsider the [reflected alphabet](I0341-paired-keys.md) if the second commitment or dictionary becomes dominant. More promising here are reusing homogeneous padding, a cheaper contraction at the verifier and a gate substitute that removes entire occurrences. Any change to the model also needs a quality comparison.

The [factorial follow-up](../observations/O0171-generated-swiglu.md#separating-two-changes) finds −3.52 points from deferral on g26 and −1.17 on the spherical arithmetic. The difference of these changes spans −4.69 to +9.38 points. Preserve the distinction between exact proof savings for a given arithmetic and selecting that arithmetic for deployment. The [affine](I0453-affine-channels.md) and [bilinear](I0454-bilinear-units.md) alternatives target actual occurrences. They require fresh quality evidence.

[The common-input bound](I0457-ffn-gram.md) nearly doubles the [safe v16 cap](../observations/O0177-ffn-gram.md). One output remains unresolved for the identity tail. Use the same bounded function for cost comparisons until both an integer lift and an independent quality assessment support a change.

The [signed quadratic and biased quotient](I0458-signed-gate.md) cover the exceptional v16 output on the entire isolated row domain. The [counterexample](../observations/O0178-signed-gate.md) rules out simply dropping the cap under the old 30-bit magnitude check. A separate inference comparison must price the new word and any wider downstream norm.

The [compact proof author](../observations/O0175-constant-suffix.md) preserves every packet, reducing mean virtual warm time by 13.5%. The [split reader](../observations/O0180-split-contraction.md) reduces virtual warm verification to 0.215 s on the same bytes. Optimizing both readers leaves the virtual arm 0.036 s slower on average. [Affine removal](../observations/O0179-affine-channels.md) is on hold. Prioritize removing a replicated stage or model pass while retaining the complete verifier and quality controls.

With [the exact prefix](../observations/O0243-prefix-history.md) the g=18 family kept the high-gap winners on this panel. Moving to g=16 raised the KL and changed some of those winners. Retain the g=18 arms as controls for [multilevel products](I0533-level-ffn.md). Price the raw Gate domain separately from the cost per occurrence.
