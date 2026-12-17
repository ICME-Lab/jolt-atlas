---
id: I0575
from: [I0001, I0099, I0230, I0248, I0253, I0360, I0363, I0435, I0456, I0523, I0525, I0529, I0533, I0543, I0559, I0565, I0567, I0568, I0570, F0202, F0253, F0256, F2495, F3116, F3561, F3562, F3563, F3821, F3822, F3833, F3834, F3845, F3846, O0242, O0248, O0258, O0269, O0271, E04041, E04044]
keywords: [Akita, exact residual, last direction, deferred summand, quadratic sumcheck, tied embedding, common model opening, integer lift, transposed Down, Qwen3-0.6B]
---

# Can the final state join all 56 output products without an update array?

The [previous join](I0570-tied-terminal.md) supplied X and D publicly, including the 28 attention and 28 FFN updates already added into D. Their difference disclosed every embedding at a live input. Replace D by a check on the original factors. Keep X and the last divisor public in the first comparison. This still reveals substantial state. Maintain one early model identity and the same order, endpoint tests and arithmetic as [once24](I0543-short-prefix.md).

## Project the whole residual first

Orient all matrices with 1024 rows of 1024 channels. Use 149 vocabulary tiles including the last zero padding. Per layer transpose the two 1024-wide pieces of O and three pieces of each of the two Down digits, giving 224 further tiles. These 373 blocks count logical matrices before any packing, exceptional weights, padding or schedule changes. Include every such change in the registration and the cost.

For each tile b in the updates write Wᵦ(i,j) for the channel j weight on inner index i. The input Uᵦ(t,i) is a fixed function of the earlier authenticated sources. On O it is the unrounded weighted sum of V. On Down the two inputs are U₀f₈+U₁f₅ and U₀f₅ at the same raw gate, with the meanings of [the two labels](I0533-level-ffn.md). Form every product before projecting time. With a fresh time point p and channel point c, use the corresponding equality weights and put

    Pᵦ(i) = Σₜ pₜ Uᵦ(t,i)
    Cᵦ(i) = Σⱼ cⱼ Wᵦ(i,j)
    D(p,c) = Σᵦᵢ Pᵦ(i) Cᵦ(i).

By [the chronological transpose](I0529-prefix-terminal.md) this is the final-state case of the more general suffix-weighted contraction. Use the actual suffix multiplier on each earlier contribution when testing all normalizations. Here they are one. Require padding of the entire displayed relation, including every update, every time and the grouped input selector.

## Delay the updates without a message

Mix the exact scores with η X(p,c). In the [mixed stars](I0568-star-opening.md), assign the extra input vertex the query c and tags η·2²⁴ times the summed chronological weights of each ID. This leaves η D(p,c) in the target. In particular D is never fixed by a freely chosen evaluation. It is the function of the earlier witnesses above.

If the current claim is Q(0)+Q(1)+λD for a quadratic Q, send Q(0) and the leading coefficient and use the ordinary update. At the new challenge x the claim becomes Q(x)+xλD. Thus no star message needs the updates. After the last star bit the scale is κ=η times the product of the challenges. This choice permits zero, just as in a sumcheck with coefficients on a single Boolean corner. No division is needed. The fixed-error test at any one wrong quadratic sum has at most two exceptional challenges. Include that loss for every round and also charge the initial time, channel and tag tests. A wrong offset cannot be chosen after the draw.

## Merge both sides at the row and channel rounds

The star terminal is the ordinary selector and one channel vector y, plus κD. In the common ten row rounds for the sparse claim append 224 pairs (κPᵦ,Cᵦ) to the existing pairs on vocabulary tiles. Fold them along the same ten low row bits. At row weights r move Pᵦ(r) onto c. Retain the separate dense reduction and merge it as in [the original proof](I0565-vocabulary-proof.md) with a fresh multiplier u. In the final channel sumcheck each update tile now has coefficients uκPᵦ(r)c. Open all model tiles at the common (r,q) with fresh channel point q. In the original physical order the channel bits come first.

Subtract the known vocabulary component at the terminal. What remains is one linear claim on the earlier inputs,

    uκ (Σⱼ qⱼ cⱼ) Σᵦ Wᵦ(r,q) Σₜᵢ pₜ rᵢ Uᵦ(t,i).

The verifier can carry the entire scalar coefficient, even if it vanishes. There is no need to receive 224 P values individually. The 224 weight claims must still be authenticated. All U sources or their defining data must already be fixed. Their verification receives these exact weights and the remaining scalar, with no adaptive reassignment of the inputs. A proof using external U, arithmetic replay or disclosed projections is conditional. If the preceding reductions need other model points, these must be aligned or opened separately.

## Integer scope

Bound H independently at all stages before using the registered envelopes. Use the true mass sum, shared value selection, gate bounds, digit products and all signed corrections. The [attention norms](../../bench/akita-opening-chain/results/folded-prefix/heads.csv) at mass 4096 and [FFN envelopes](../../bench/akita-opening-chain/results/level-ffn/layers.csv) at one refinement then have a useful joint bound. If the sum of all caps, the scaled input and a separate claimed bound fit below the modulus, a field equality at every Boolean coordinate lifts without intermediate carry claims. This does not prove the hypotheses and does not lift an arbitrary random projection. The score crossings and every causal read remain required. Compare against the [per-stage lift](I0523-folded-prefix.md) when that cumulative bound fails, especially on larger models.

[F3852–F3859](../Akita/DeferredUpdates.lean) and the [axiom audit](../../bench/akita-opening-chain/results/deferred-updates/axioms.log) check the delayed quadratic term, its one-step discrepancy bound, both changes of summation order, the remaining linear input query and the two conditional lifts. This leaves the registered matrix bounds and the authentication of every earlier source to the application.

[The registration study](../observations/O0276-deferred-updates.md) found one exceptional O entry and a sufficient all-prefix bound under the stated assumptions. The raw input columns would cost over 42 GB across the panel if disclosed as i64. Reduce the true activation and value sources before the shared model opening, and count the corresponding lookup work.
