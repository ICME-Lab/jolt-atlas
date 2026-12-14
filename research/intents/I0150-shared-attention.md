---
id: I0150
from: [I0001, I0109, I0110, I0139, I0141, I0144, I0145, I0147, I0148, I0149, F0332, F0334, F0655, F0659, F0660, F0676, F0682, F0692, F0693, F0695, F0696, O0001, O0008, O0011, O0012, O0013]
keywords: [causal attention, shared commitment, grouped-query attention, diagonal swap, maximum gather, weighted lookup, Logup*, LogUp-GKR, virtual rounding, Akita, Qwen3-0.6B]
---

# Can a single Akita group bind every attention read of the full Q10 request?

The [reference equations](I0148-existing-qa.md) and [matched checkpoint views](../observations/O0013-s13-layer.md) specify two different checks on the same data. The original model proof needs the raw projections at its initial random point and the two rounded o tiles at the column point after ten rounds. Authenticate both there. Keep the weight and digit protocol, residual proof and token checks. Use the exact Q10 lookup, two signed roundings, grouped KV sharing, all prompt and predicted positions and all 28 layers.

## Make the missing diagonal a known term

Apply the [two-axis mirror](I0149-causal-reads.md). For high row i only, transpose its selected key pᵢ and i before storing the strict prefix. This leaves the winner at the omitted diagonal. The gap there is zero, the weight e(0) is known, and the value is V at pᵢ. A tie needs no ordering rule. Keep the selector public and fixed before challenges, and require pᵢ≤i. Low rows need no transposition.

For coefficients C from F0690 with zero tail, set δᵢ=Cᵢ,pᵢ on high rows and zero otherwise. Reading the reordered K or V adds δᵢ(Kᵢ−Kₚᵢ) or δᵢ(Vᵢ−Vₚᵢ). Thus the change to Cᵀu is u∘δ minus scatter(u∘δ,p), with unchanged row masses. Include all corrections at the actual sumcheck terminals. One rectangle per head costs T²/2 entries for even T. Charge the padded capacity, including slack positions.

This uses the attained reference of [FlashProve §11.3](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md#L304-L349), [Sable's triangular and selected-key reductions](https://arxiv.org/pdf/2611.14083#page=19) and the existing Akita [I0145](I0145-head-check.md) lookup. FlashProve authenticates a secret selection. The current experiment reveals the indices and uses the extra freedom to omit that known entry.

## Let the range proof ask the output question

Use signed 16-bit polynomials for the raw queries and keys, their normalized versions, upper remainder limbs, rotated results, values, rounded o and U=⌊D/65536⌋ offset by 32768. Include public sparse high corrections where needed. For each layer use 16 query, 8 key and 8 value heads. Use the same K,V polynomial for both queries of a group. Side information includes row energies for Q and K, one selector per query row and public frequency tables. All precede challenges. This is a non-hiding experiment.

First check scalar ranges by the [I0147 product](I0147-residual-product.md). Include the low words, scaled byte and rotation remainders, D−65536U and both output slacks H=2N+Z−2Zo and J=2Z−1−H. Use [F0332–F0334](../Akita/ScoreBridge.lean), [F0676](../Akita/Residue.lean) and [F0655–F0659](../Akita/Poles.lean) with their integer hypotheses. The restrictions D<2³² and H,J<65536 are completeness restrictions to measure. Never silently clamp an invalid witness.

Suppose the terminal product check reads the two slacks with coefficients αᵢ b_c and βᵢ b_c, with Σ b_c=1. Set s=2(α−β), r=α+β. The required scalar is

    Σᵢⱼ e(Uᵢⱼ div 16) [sᵢ (Vⱼ(b) − oᵢ(b)) + rᵢ] − Σᵢ βᵢ.

Add omitted winners with weight e(0) and zero out dummy row weights. Now N,Z,H,J and e(U div 16) need no individual commitment or public encoding. Each real row has a positive denominator because its winner is attained. The residual product leaf is an adaptive read of these virtual quantities. Their integer definitions are fixed by the original commitment, regardless of the later lookup query. The histogram covers their real integer values, including multiplicities.

## Check the read without transmitting all pairs

Use the [Logup*](https://opencryptology.org/2025/946) weighted bins of I0145. After fixing the slack query, send the sum Cᵤ of its bracketed weights for each occupied U bin. Only then sample a fresh z. Reuse the [fraction tree](https://opencryptology.org/2023/1284) to authenticate the numerator and denominator with leaves (bracket, z−U). Require the product of all denominators to match ∏ᵤ(z−u)^mᵤ with fixed nonnegative counts and the sum of fractions to match Σᵤ Cᵤ/(z−u). Check denominators are nonzero. This separates membership from the weighted identity when the coefficient of a bad bin vanishes. The Cᵤ and the correction at the omitted winners must feed the earlier product query. No independent choice of a row denominator remains.

Reduce all final linear reads, energies and the centered key product of F0696 to the same Akita point. Keep cost of forming pairs on the prover, extra polynomial storage, public data and final openings in view. Compare against I0147 on the same requests. A complete Fiat–Shamir and lattice security analysis remains outside an algebraic test.

## Full requests

[The 11 additional lemmas](../Akita/Winner.lean) derive the swapped read, selected contribution, projected slacks and integer bounds. [The full run](../../bench/akita-opening-chain/research/causal/README.md) implements them together with the [residual proof](I0147-residual-product.md). The [seven checks](../../bench/akita-opening-chain/results/causal/compare.csv) use 26 to 1,024 input positions, including a 1,001-prediction prefix. The [independent audit](../../bench/akita-opening-chain/results/causal/audit.csv) compared the actual row data with the dense causal calculation. It covered 956,039,168 quotient slots including padding and 886,331 high rows requiring a nontrivial exchange. These runs share some input sequences.

For T=1,024, recovering an individual transposed read costs O(T) per head. The verifier still processes the rotation coefficients, public bins and corrections, signed planes at the final point and the Akita proofs. The prover retains the packed T²/2 table per head and its auxiliary checks. [O0014](../observations/O0014-attention-cost.md) shows the price of the smaller message. [I0151](I0151-root-interval.md) addresses the largest component of the new side file.
