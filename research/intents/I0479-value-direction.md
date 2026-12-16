---
id: I0479
from: [I0001, I0150, I0157, I0435, I0436, I0471, I0474, I0478, F0767, F0768, F2962, F2963, F2964, F2965, F3197, F3272, O0192, E03400, E03401, E03402, E03404]
keywords: [value projection, output projection, RMSNorm, common mass, grouped query attention, signed lift, registration, residual difference, virtual value]
---

# Can the entire value projection remain virtual?

The last [spectral bound](../observations/O0192-gram-cap.md) was too loose for one layer. A single row of the output matrix selects one direction of the V head. All 128 value coordinates use the same nonnegative attention weights within a query head. This makes cancellation inside the row available at registration.

## Bound the projected update

For one output and one query head let o be the 128 coefficients of the corresponding output segment and W the 128×1024 value weight matrix of its key group. Form a=Wᵀo. Under [the normalization hypotheses](I0478-gram-cap.md), Y=g⊙t−e with ‖t‖≤u and ‖e‖≤64. By F3273,

    |oᵀWY| ≤ u ‖g⊙a‖ + 64 ‖a‖ = L.

Recompute L with both roots rounded upward. For the [prime V rule](I0478-gram-cap.md) use ceiling(m L/65437)+ceiling(‖o‖₁/2) by F3274. For an unrounded V use L directly. Each head with total mass R now contributes at most R times its bound by F3275. Sum the bounds for each output and take the largest as A. A pair of heads with the same V can have different attention weights. Their O segments need separate bounds. Taking absolute values earlier is unnecessary for the final sum. Intermediate partial products require their own arithmetic plan.

## Use the canonical states twice

For denominator d>0 and numerator N compute z=floor((N+floor(d/2))/d). Set T=floor((A+floor(d/2))/d), so |z|≤T. Suppose X and X′ are the states immediately before and after this one residual addition. With canonical signed low words in [−32768,32768) and high parts H,H′, require |H′−H|≤k=ceiling(T/65536). This follows from the honest bound and implies |X′−X|≤65536k+65535 by F3276. A compressed high directory needs to account for all default and exceptional pairs as in [F0767](../Akita/ChannelDefaults.lean).

Check a remainder r in [0,d) and the field equation N+floor(d/2)−r=d(X′−X). F3277 gives the correct integer quotient provided

    A + floor(d/2) + d (65536k+65535) < P.

Both low words already have independent tests for the following normalization stages. This requires those ranges and the public high check before the lift. It needs no weak short product on the quotient. The absolute high range of X′ must still be enforced separately.

## Which V precision to pay for

With R=2²⁰ and Q12 O, the rounded V variant uses d=4294639621 close to 2³². It needs the V source and a V residual test plus one high O remainder and two O tests per output when input and output widths agree. With Q12 for both matrices and no V rounding use d=R·128u·4096. Then the row under [the common-mass proof](I0436-virtual-mass.md) reads a projected V that is linear in Y after the two weight projections have been checked. It needs no V source or V remainder. It does require both matrix reads, potentially larger signed intermediates, and up to three ordinary O remainder digits in the tested schedules. A non-dyadic u also changes the top alphabet.

[The model screen](../observations/O0193-value-direction.md) supports the rounded construction across all layers and a 17-bit total with the virtual one. It motivates trying a [coupled low path](I0442-coupled-rounding.md) or changing the registered weight grids to shorten the remainder. Quality, proof linkage and an actual time advantage remain open.

[Lean proofs](../Akita/ValueDirection.lean) and [axiom checks](../../bench/akita-opening-chain/results/value-direction/axioms.log) cover the conditional inequalities and lift.
