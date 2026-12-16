---
id: I0454
from: [I0001, I0092, I0154, I0184, I0362, I0363, I0364, I0376, I0426, I0432, I0443, I0453, F0732, F0734, F0738, F1114, F1856, F2893, F3019, F3020, F3088, F3089, O0170, O0173, E03203, E03204, E03205, E03206]
keywords: [bilinear MLP, SwiGLU, heterogeneous weights, time sumcheck, Buzano inequality, integer envelope, uniform error, activation substitution]
---

# Can two projections retain useful curvature at lower proof cost?

Static [affine substitutes](I0453-affine-channels.md) lose interactions between the Gate and Up paths. Keep a product of two raw projections on a selected set S of channels. [GLU variants](https://arxiv.org/pdf/2002.05202#page=2) and [bilinear MLPs](https://arxiv.org/abs/2410.08417) give architectural precedents. A trained bilinear model does not establish the accuracy of a local replacement in an existing checkpoint.

For normalized row Hᵢ, replace selected products by

    (Hᵢ · uⱼ) (Hᵢ · gⱼ) + Aⱼ(Hᵢ).

Here A is a static affine function of the original row. One design rounds the two registered vectors to complementary projection scales summing to 30. Absorb any real-valued slope into a vector before rounding. Compute the product and correction with no per-unit rescaling. Use the original [v16](I0443-virtual-swiglu.md) Down and round at its output. Preserve every other gate. Include the cost of new registration and projections. The rounded columns may have to differ from the original ones. For a fixed model they can replace the original columns wherever no other branch needs them.

## The degree-two part

For projected Down entries vⱼ and time direction w, prove Σᵢ wᵢ Σⱼ∈S vⱼ Uᵢⱼ Gᵢⱼ. Set U,G to zero on padded input rows and take the affine part separately by F3089. With a common equality direction, [F0734](../Akita/WeightedRound.lean) applies to the product along time. Bind the endpoint difference and the weighted curvature before sampling the next coordinate. No activation table or early Akita plane for these products is needed. At the last step F3097 gives both projections from one weighted sum of H. In a public boundary check the verifier still has to compute the projected matrices. A committed model also requires a hidden product reduction, registration and the corresponding openings. For an unbatched power-of-two width T the time recursion visits (T−1)|S| pairs. Count honest field work on both factors, the retained nonlinear tree, its padding and integration with the output projection.

## Several incoming directions

Suppose different layers have different old weights w for the current bit. Write A(z)=(1−z)a+zb and B(z)=(1−z)c+zd at each remaining index. Choose public s,t with st=w(1−w). Then

    A(w+sr) B(w+tr) = (1−w)ac + wbd + r L + (r²−1) K,
    L = s(b−a) B(w) + t(d−c) A(w),
    K = w(1−w)(b−a)(d−c).

Sum this identity over the other axes with all remaining weights (F3095–F3096). The constant plus the quadratic coefficient equals the old claim, independent of w. A wrong aggregated claim leaves a nonzero polynomial of degree at most two, hence at most two bad choices of a fresh field element in this round. Include the earlier batch test, all later reductions and the PCS assumptions separately. For each layer the same w,s,t must apply across the hidden channels for a single time contraction per factor.

- Taking s=1, t=w(1−w) always works, including at zero or one. Two generally different time reads remain, one for each leg. Compare with the [opposite-power fold](I0426-unit-columns.md) putting all the weights on one leg.
- If s=t is possible, both legs read the same row at the terminal. A prospective choice of the earlier coordinate w=z²/(1+z²) admits s=t=z/(1+z²). Account for the excluded denominator roots, two-to-one mapping and loss in every earlier challenge argument. The next coordinate obtained by interpolation need not satisfy that condition.
- With a third coefficient, include the affine bit weight (1−r)(1−w)+rw in the polynomial at r, and apply ordinary cubic sumcheck. This retains a common row. Even simpler, check whether the upstream reductions can share a challenge.

This is an application reduction. It never interprets a short Akita response as a generic ring bilinear product. [Quadratic Fold](I0362-quadratic-state.md) has additional constraints.

## Signed product bound

Use a common integer denominator for any preconditioning. For integer vectors x,u,g with X=x·x≤R², set s=2(x·u)x−Xu. F3098–F3100 give

    s·s=X²(u·u),
    2(x·u)(x·g)=s·g+X(u·g),
    2|(x·u)(x·g)| ≤ floor √(R⁴ (u·u)(g·g)) + R² |u·g|.

This specializes the [projection form of Buzano’s inequality](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/02E097E7194922A9AA9C329F1359C111/S0004972715001525a.pdf/buzanos-inequality-holds-for-any-projection.pdf#page=2). No inverse norm is needed. Floor the half result, add a separate bound for A and check the complete Down accumulation against the allowed integer interval. If the two vectors are nearly orthogonal the product cap approaches half of the separate continuous Cauchy estimate. A cap on each dot is still useful for choosing a machine representation.

## A limitation independent of width

Along any ray t x, a sum of such substitutes is a quadratic q. By F3101,

    q(2)−q(−2)−2(q(1)−q(−1)) = 0.

A ray where Gate and Up both equal t in real units gives Q10 product targets 3608, 488, 749 and 275 at those arguments, using the [v16 table](../../bench/akita-opening-chain/research/swiglu-quality/model.py). The same expression on them is 2172. Its absolute coefficient sum is six, so the maximum product error is at least 362 in Q10 units. F3102 checks the integer version. Multiplying all target codes by a common positive scale gives the corresponding lower bound by the same inequality.

These four points need not occur in one model or on its normalized support. The obstruction gives no lower bound after mixing with remaining nonlinear units, on average over inputs, or on a task score. Measure the empirical residual against the [affine alternatives](I0453-affine-channels.md) and test the whole procedure with a fixed set selected elsewhere. Charge additional openings even if both schemes remove the same number of lookups.

[Lean module](../Akita/BilinearUnits.lean) and [axiom checks](../../bench/akita-opening-chain/results/bilinear-units/axioms.log).

[O0179](../observations/O0179-affine-channels.md) makes a full all-layer run based on an isolated proxy less attractive. A bilinear substitute should first improve the held-out layer output in a proof-relevant block of units. Test especially whether changing a few sensitive layers dominates the error.
