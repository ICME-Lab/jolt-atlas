---
id: I0453
from: [I0001, I0092, I0149, I0266, I0341, I0392, I0432, I0443, I0445, F1114, F3020, F3021, F3022, F3023, F3024, F3025, O0170, O0172, O0173, E03188, E03198, E03199, E03200]
keywords: [SwiGLU, activation substitution, affine channels, channel sharing, structured pruning, weighted lookup, hidden axis, calibration, signed envelope]
---

# How many nonlinear gates does a proof-friendly FFN need?

[O0173](../observations/O0173-swiglu-proof.md) puts a large share of warm virtual FFN time in the tree over actual occurrences. A shorter alphabet alone leaves most of this work. Revisit the unit of sharing from [O0172](../observations/O0172-remote-buckets.md). Moving it from query positions to a static hidden axis makes aggregation a public change of basis and avoids private selection addresses.

## Approximate inference, exact proof

Keep [I0443](I0443-virtual-swiglu.md)'s spherical input H, raw projections U and G, Down D and final rounding. Fix a subset S per layer before evaluating any prompt. On S replace Yᵢⱼ=f(Gᵢⱼ)Uᵢⱼ with

    cⱼ Uᵢⱼ + 16 bⱼ Gᵢⱼ + dⱼ.

Here U is Q20, G is Q16, c and b are signed Q10 and the intercept is Q30. A constant gate is the subcase b=d=0. Both zero and output-mean replacement are included. A change in this formula changes the model. Require a proof of the complete new integer model and test its quality on independent inputs.

Project an output by time direction w and channel direction β. Write v=Dβ, h=Σᵢ wᵢ Hᵢ, m=Σᵢ wᵢ over active positions. The selected contribution is

    Σⱼ∈S vⱼ (cⱼ h·Wuⱼ + 16 bⱼ h·Wgⱼ + dⱼ m).

F3088 and F3089 show why the time dimension can disappear before the two linear maps. A public-stage reader can compute this from the registered columns. A committed model needs additional openings or a bound precomputed linear map. Account for these, the time contraction and the surviving dictionary. A reduction in occurrences can leave the padded power of two unchanged. The fractions and support test from I0443 use only the remaining units. There is no r contribution from S.

## Retaining a small nonlinear subspace

More generally approximate the label vector by p C, where p contains a smaller set of nonlinear labels and C is static. Add any affine path as above. F3090 gives the numerator for active occurrence (i,a)

    wᵢ Σⱼ Cₐⱼ Uᵢⱼ vⱼ + r.

Its paired checksum sums p over the short set. At the terminal in direction q over a, F3091 moves q through C before the usual projected Up product. One weighted occurrence per retained gate still suffices. C can also have repeated one-hot columns. Dense sharing could cost more for the honest witness than it saves in the tree. A separate option predicts a removed product from other products with static coefficients and folds the result into Down. Evaluate resolution, coefficient growth, the weight registration cost and honest matrix traffic in either case.

F3092 bounds the total absolute affine and mixed terms. Use the same Q30 limit 32768 Mᵤ per original unit as in I0443 with Mᵤ, M_g the respective Up and Gate integer envelopes. In the affine case demand |c| Mᵤ + 16 |b| M_g + |d| ≤ 32768 Mᵤ. For a signed integer mixer add 32768 Mᵤ Σₐ |Cₐⱼ| on the left for each mixed unit. A fractional mixer requires explicit accounting for its denominator. These are sufficient conditions. An observed small peak cannot justify lifting a congruence to the integers.

## Choosing channels

[Learning to Linearize](https://arxiv.org/abs/2301.09254), [FLAP](https://arxiv.org/abs/2312.11983) and [WLR](https://www.sciencedirect.com/science/article/pii/S0893608026003023) motivate changing the nonlinear part and compensating for removed activations. For a constant gate, F3093 gives the isolated real optimum Σ U²f / Σ U² when the denominator is nonzero. The excess loss is exactly the weighted squared distance, so a nearest admissible code is optimal on that grid. A two-slope regression can fit the product, then project coefficients to an admissible integer tuple. This last step need not be optimal.

Rank within a layer by the isolated squared residual times the squared norm of the Down column. F3094 bounds the joint squared loss by the sum of these scores times the number of removed units. Correlations can make this bound loose. Probe all layers together using data outside the fit. Compare identical subsets and independently chosen subsets. The offset, hidden projections, masking and reordering are model choices that must be bound.

[Lean proofs](../Akita/AffineChannels.lean) and [axiom checks](../../bench/akita-opening-chain/results/affine-channels/axioms.log) cover the identities and bounds. They leave open the task-level quality, the optimal selection, end-to-end proof costs and transfer across dense, shared and routed experts. For routing, form the corresponding weighted sum of H per expert and charge the routing test before claiming the same contraction.

## Assessment

In the [complete fixed screen](../observations/O0179-affine-channels.md), removing as little as 2.08% of the nonlinear units with independent affine fits changes the conditional distribution substantially. At 256 units the better calibration score loses to both mean compensation and independently scored deletions. Put the uniform affine schedule on hold. A useful next test should locate sensitivity by layer and distinguish calibration error, cross-unit correlation and downstream amplification. [Joint reconstruction](https://www.sciencedirect.com/science/article/pii/S0893608026003023) in the surviving Down grid can remove occurrences with no extra dense map on the proof side if the integer row bounds still pass.

[O0181](../observations/O0181-channel-gram.md) finds a 50.55-fold increase in the isolated score for the 64-unit fits on fixed target rows, versus a joint/diagonal ratio of 1.001. Ten layer-unit pairs account for 54.71% of the resulting diagonal loss. The next selection needs to test activity beyond one calibration domain before considering a larger correction.
