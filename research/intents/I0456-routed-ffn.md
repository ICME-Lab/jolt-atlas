---
id: I0456
from: [I0001, I0026, I0039, I0054, I0119, I0123, I0225, I0228, I0230, I0235, I0248, I0253, I0266, I0310, I0392, I0404, I0443, I0454, F1583, F1584, F1639, F1640, F1642, F1644, F1645, F1646, F2180, F2181, F2182, F2711, F2712, F3018, F3022, F3023, F3024, F3025, F3096, O0077, O0082, O0132, O0173, E01177, E01932, E01940, E03215, E03216, E03217, E03219, E03220, E03221, E03222, E03223, E03224]
keywords: [routed SwiGLU, virtual FFN, mixture of experts, sparse aggregation, Gate, Up, Down, common model opening, expert masks, shared projection, Akita]
---

# Can an active-slot FFN bring three matrices to one Akita point?

In the [previous model reduction](I0253-early-inputs.md) different tensors entered the Gate and Down products. [Virtual SwiGLU](I0443-virtual-swiglu.md) removes the explicit Down input. The [public experiment](../observations/O0173-swiglu-proof.md) recomputes every projected matrix entry at the verifier. Seek one model reduction for the address, weight and projected Down checks, also when routing selects several experts per position.

## Scope and active slots

Start with one layer, one request and a public list of active slots t. Write Hₜ for the normalized input of its position, e(t) for the selected expert and mₜ for its routing coefficient. Distinct slots may have identical Hₜ. Include a shared expert explicitly or as a separate dense relation. Fix these inputs or binding commitments before any output challenge. Require the router and its ordering, coefficient quantization and all activation functions to be checked elsewhere. If the slots are private, their addressing and the access masks require additional proofs.

With hidden index j and channel l, store G,U,D in the same (e,j,l) order. This transposes Down. An active contribution to output l is

    mₜ Σⱼ f(Hₜ · Gₑⱼ) (Hₜ · Uₑⱼ) Dₑⱼₗ.

The output includes all the contributions before its final rescale. This requires a common denominator, exact integer lifting and no intervening per-expert rounding. Changing the integer rule reopens quality. For nonnegative coefficients summing to M, budget M times the largest routed output bound and the separate shared branch. The [Maverick trace](../observations/O0082-maverick-routes.md) supplies a distribution for a layout question. This formula does not purport to reproduce the FlashProve integer model.

Project by time and channel coefficients α and β. One virtual occurrence has key Hₜ·Gₑⱼ and weight αₜ mₜ (Hₜ·Uₑⱼ)(β·Dₑⱼ)+r with the active-unit mask r of [I0443](I0443-virtual-swiglu.md). Zero-padding contributes neither occurrence nor mask. Keep its checksum, support, histogram and pole checks. At a fraction-tree terminal let the position-slot weight be pₜ and hidden weight hⱼ. Remove the known mask mass. Mix the address and weight obligations after their target values are fixed. The result has the form

    Σⱼ hⱼ Σₜ (aₜ Hₜ·Gₑⱼ + bₜ (Hₜ·Uₑⱼ)(β·Dₑⱼ)),

where a contains p and its mixing multiplier, b includes p, α and m. All these multipliers are applied on the original Boolean slots.

## First reduction over small tables

Define

    Aₑ = Σ_{t:e(t)=e} aₜ Hₜ,     Bₑ = Σ_{t:e(t)=e} bₜ Hₜ,
    Pₑⱼ = Aₑ·Gₑⱼ,   Qₑⱼ = Bₑ·Uₑⱼ,   Rₑⱼ = fₑ (β·Dₑⱼ).

Here fₑ is one on every selected expert. For clarity it is a public flag independent of the activation function. It may be one everywhere. The desired sum is Σₑⱼ hⱼ(Pₑⱼ+Qₑⱼ Rₑⱼ). By F3109–F3110 the honest author can aggregate P,Q from raw dots at the active slots already visited for the lookup, charging their retention or regeneration. R was needed before building the histogram. Reusing these values in the author does not make any one of them trusted advice.

Reduce the sum over hidden and expert axes. Use a cubic sumcheck when h is an extra interpolated factor, or [weighted quadratic rounds](I0154-weighted-rounds.md) for a compatible shared equality direction. The endpoint uses the product of the two extensions. Extending their Boolean product would change the polynomial. For the new directions z on hidden and p on expert, write

    ⟨W⟩ = Σₑ pₑ Σⱼ zⱼ Wₑⱼ.

After handling the known weight, the remaining scalar is ⟨P⟩+⟨Q⟩⟨R⟩. When h is carried in the polynomial one can keep its evaluated factor in both terms without dividing. Bind c claimed to equal ⟨R⟩. Add a fresh λ times this obligation. A false scalar or incorrect c can match the resulting affine equation at at most one λ by F3113, for any fixed true tables. Apply this after all previous draws. Include sumcheck error and the earlier mixing tests separately.

## Second reduction and physical orientation

For X=G,U,D write X′ₑₗ=Σⱼ zⱼ Xₑⱼₗ. By F3111–F3112 verify

    Σₑₗ (pₑ Aₑₗ G′ₑₗ + c pₑ Bₑₗ U′ₑₗ + λ pₑ fₑ βₗ D′ₑₗ).

This is an ordinary quadratic sumcheck over e,l on the three pairs of arrays. Supply each masked coefficient as its own Boolean array. At the new expert and channel point q,v each matrix has the common query Σₑⱼₗ qₑ zⱼ vₗ Xₑⱼₗ (F3116). Use the same ordering in the registered model. Price authenticating that orientation and the Akita opening. Skipping inactive slots in the first step does not generally skip unused matrices here. An inactive coefficient can pair with an active one under interpolation.

F3114–F3115 reduce the first two coefficient reads with a shared feature projection Hₜ·v. Their expert factor is qₑ₍ₜ₎ pₑ₍ₜ₎. Multiply those two weights before folding. One can mix the two H obligations after fixing their individual scalar claims. For the third mask use the public flag and channel test. With hidden routing or secret inputs impose the corresponding selector and H openings. The last feature direction is common across layers even if the earlier contribution tags differ.

Place additional high role or layer bits in the second reduction, carrying their independent mask entries. In the first reduction use a shared hidden direction or explicit polynomial factors as needed. The calculations below use the [architecture inventory](../observations/O0132-qwen-targets.md) and [original model layouts](I0230-single-root.md). They are logical counts before any Akita catalog restrictions.

| FFN family | Common panel | Occupied 2³⁰ domains for the listed matrices |
|---|---|---:|
| Qwen3-0.6B dense | 28 layers × 9 pieces × 1024 × 1024 | 252/1024 |
| Qwen3.5-9B dense | 32 layers × 9 pieces × 4096 × 4096 | 4.5 |
| Qwen4 routed | 40 layers × 3 matrices × 256 × 512 × 2048 | 30 |
| Qwen4 shared | 40 layers × 3 matrices × 512 × 2048 | 120/1024 |
| Maverick routed | 24 layers × 3 matrices × 5 pieces × 128 × 8192 × 1024 | 360 |

A dense width 3d contributes three hidden pieces for each matrix. A feature split into several pieces must reconstruct each projected dot before multiplying it. Powers of two permit exactly four Qwen4 routed tensors in one 2³⁰ domain. The Maverick count equals the older count. The potential saving is in the common query, the surviving trace and the number of matrix contractions.

A post-scale depending only on e,l goes into the coefficient mask. Distinct multipliers may then require extra H queries. For a scale varying with a hidden group, split j into group and lane. Apply [F2711–F2712](I0404-group-scales.md) with the common low direction on the lane. Carry the original group weight, scale and affine offset into a second reduction with that extra group axis. Include the sum of lane weights for the offset. This preserves a common physical point if all three stored panels use compatible groups. It increases the size of the secondary arrays.

## Multiple recipients

Keep separate local proofs for each recipient. Synchronize compatible challenges after binding all relevant messages. The first terminal can align z even with different hidden weights, by carrying them as polynomial factors. Share the model contraction at z and the final (q,z,v) opening. With a common earlier β the honest Down contraction also serves the entire union. A local proof can apply its own support mask. It need not use another recipient’s private support. Combining two products before authenticating the local masks can introduce cross terms or dependence on peer data.

With a shared lower direction on 1024 features, contract each such block once and finish with the recipient’s own upper direction. F3117 proves the rearrangement. F3118 shows that for a nonzero low direction the possible factorizations are exactly those on the high coordinates. The [common-column rank result](I0310-common-columns.md) therefore applies to those shorter rows. Distinguish matrix traffic from arithmetic. An independent family of products can also read the model in a single pass.

A real shared transcript must address synchronization at unequal lengths, adaptive peers, binding of the slot and its messages, individual verification, proof bytes and Fiat–Shamir security. A common round root with local authentication paths is one candidate. No peer’s private input is available to the independent reader. Charge retained messages, model scans before and after the histogram and the later PCS response. The [Lean results](../Akita/RoutedFFN.lean) and [axiom report](../../bench/akita-opening-chain/results/routed-ffn/axioms.log) cover the algebraic claims under the stated assumptions.

## Assessment

The [route replay counts](../observations/O0176-routed-ffn.md) favor sharing the early projection when a batch is long and alignment is cheap. At 24 × 1024 positions the active union retains 93.46% of the dense work for this projection. Prioritize the common matrix point and price a full shared contraction before adding an authenticated sparse union. A single request cannot use this sharing. For short rows, eliminating a full second model scan or authenticating an active subset could matter much more. The outstanding questions are the relation between the early and late directions, model registration, integer headroom and how much a single reader must retain or open.
