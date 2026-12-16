---
id: I0430
from: [I0001, I0392, I0396, I0397, I0399, I0401, I0406, I0417, I0421, I0422, I0423, I0424, F2673, F2674, F2675, F2676, F2694, F2695, F2696, F2697, F2790, F2864, F2865, F2871, F2873, O0146, O0147, O0148, E02927, E02997, E02998, E02999, E03000]
keywords: [Gated DeltaNet, retention energy, scalar decay, endpoint, innovation quantization, feedback, expiration, proof budget]
---

# How much does a change of clock or gate affect the final read?

[Storage precision affects long generations](../observations/O0134-bf16-quality.md). [DAMP](https://arxiv.org/html/2608.27513v1) and [STEPQuant](https://arxiv.org/html/2609.38169v1) study how state errors survive. For the [implicit integer recurrence](I0417-delta-innovation.md), the live matrix never needs a coordinate round. The clock changes the weight of an entire write, while the scalar drive can change through innovation rounding, value quantization and gate choice. There is a useful bound for perturbations along the same key k.

## A sharper one-step energy charge

Use the [write](I0397-delta-energy.md) with state x and drive f. With z=⟨k,x⟩ and h=2−b‖k‖² we have

    x′ = x + k(f−b z)
    b h (‖x′‖²−‖x‖²) + (h(f−bz)−f)² = f².

Thus an allowance C≥0 covers the increase when b≥0, h>0 and f²≤bhC. For b=0 this requires f=0. For f=bv the charge b v²/h suffices. With unit keys and b=1/2 this is v²/3 compared to the earlier v²/2. F2932–F2933 complete the square without assuming a nonzero gate. Equality for b>0 is possible when h(f−bz)=f.

## Two trajectories at one endpoint

Compare two full trajectories x,y over writes i=0,…,T−1. Use decays a,d, scalar gates b,c and targets v,u. Pick r_T=s_T=1 and propagate rᵢ=rᵢ₊₁aᵢ, sᵢ=sᵢ₊₁dᵢ backward. These formulas include zero decays. At step i set X=rᵢ xᵢ, Y=sᵢ yᵢ, V=rᵢ₊₁vᵢ and U=sᵢ₊₁uᵢ. The transported next states are writes on X,Y with targets V,U. Their difference is a write on X−Y at any comparison gate m with drive

    f = m(V−U) + (b−m)(V−⟨k,X⟩) − (c−m)(U−⟨k,Y⟩).

Taking m=max(b,c) keeps only the innovation of the lower-gate trajectory in the last two terms. Pay the F2933 charge with m and f. F2934–F2936 telescope over time. For common gates and a zero start, F2937 gives

    ‖x_T−y_T‖² ≤ Σᵢ bᵢ (rᵢ₊₁vᵢ−sᵢ₊₁uᵢ)² / (2−bᵢ‖kᵢ‖²).

Realized innovation errors enter v or u directly, e.g. vᵢ=Vᵢ+εᵢ/g for |εᵢ|≤1/2. Use the actual errors from the finite-window calculation even though the comparison trajectory has no window. Recomputing their rounds could change the drives. A common final unit-bounded query costs at most the state discrepancy. F2938 adds a separate expiration allowance and output round. Changes to the key directions, queries, router or upstream residuals require other estimates.

## Remove the large lift constant from the expiration budget

Take a finite already valid run of the [window rule](I0424-window-envelope.md). In value units let M be the largest norm of any full normalized prefix of the supplied writes and G a uniform bound on the matched unexpired trajectory. Put p=2^W and c=s/H, the current clock mantissa divided by its minimum. The omitted prefix has norm at most M/(cp) and the live state differs from the matched trajectory by at most 3M/(cp) from [the exponent jumps](I0401-delta-forgetting.md). At a prefix attaining M, c≥1 gives M≤G+4M/p. For p>4 substitute back at the endpoint to give

    ‖live_T−matched_T‖ ≤ 3G / (c_T (p−4)).

F2939–F2941 show the recombination and absorption. Charge zero before the first deletion. The derivation uses a maximum of a finite, valid run. Lift untrusted quotients in causal order before using this quality estimate. There is no extra commitment to a comparison state or an error vector.

The [Lean facts](../Akita/RetentionEnergy.lean) and [axiom checks](../../bench/akita-opening-chain/results/retention-energy/axioms.log) handle the deterministic inequalities. The fixed product pH=2¹⁷ of [I0423](I0423-window-radix.md) permits a comparison of the two sources of error at the same upper bound on the divisor. Head-specific W,H can still change public tables, exponents, scheduling and terminal costs.
