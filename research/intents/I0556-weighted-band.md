---
id: I0556
from: [I0001, I0399, I0417, I0424, I0467, I0483, I0512, I0554, I0555, F2674, F3188, F3190, F3191, F3192, F3194, F3742, F3743, F3746, O0185, O0256, E03910, E03911, E03912]
keywords: [Gated DeltaNet, finite window, logarithmic clock, expiration, weighted energy, geometric decay, raw state, Akita]
---

# Can the same finite-band inequality charge recent writes more than ancient ones?

[Live energy](I0555-live-moment.md) bounds every prefix with all earlier drives. In a long or rapidly forgetting head this can be excessive even for legitimate low signal. Resetting the bound when the entire window empties helps on huge jumps. A more useful estimate would also handle histories that never empty.

## Use the units of the requested scalar

Let z be the interpreted state with value drive v, effective amount b and key k. At clock 2ᵉs use the raw state Z=s·z throughout the band. In the [prime recursion](I0554-prime-clock.md) this is 128P/B with B=65536. A within-band change of mantissa leaves Z unchanged until a write. The raw drive and effective amount are s·v and s·b. Raw query coefficients are B times the contraction of Z by Q/128. In particular no upper to lower mantissa ratio appears in the geometric shift. This change of units alone gives an energy inequality with decay coefficient 1/2 for W≥1, even on the schedule which failed the unweighted test in [O0185](../observations/O0185-band-energy.md).

Multiply the whole raw trajectory in band e by λᵉ. The finite window still drops the same terms and the effective interband coefficient is d=λ/2. The identity for the incoming sequence now reads

    xₑ₊₁ = d yₑ − d^(W+1) yₑ₋W + d^(W+1) xₑ₋W.

The sufficient condition is d+2d^(W+1)≤1. At W=9 take d=3/4 and λ=3/2. The [finite prefix argument](I0467-band-energy.md) charges the current incoming energy and all earlier ones to only earlier ends. In these units, the read at t obeys

    ‖lₜ‖² ≤ B² Σ_{i≤t} (4/9)^(eₜ−eᵢ) sᵢ² ‖vᵢ‖².

This includes the post-write state in the last partial band. Use the same estimate for a pre-write state, omitting that write. For a deterministic public bound with |V|≤4096 and 128 value channels, overestimate 4/9 by 1/2. Starting at zero update A by s² plus the ceiling of the old A divided by 2 to the power of the exponent jump. A safe bound on ‖lₜ‖² is B² A·128(4096g+1/2)². An arithmetic implementation can accumulate the upper bound directly in integers. This need not expose any additional private moment if the clock is already public. For a private clock charge the proof of the bound or any extra disclosure.

## Second use of the same units

At λ=1 sum the innovation charge in raw units. Since s·b=ρDU/B, the estimate becomes Σ(ρDU)² ≤ 4B² Σ s²v². This suffices for the field moment argument of I0555 when s≤512 and the other magnitude conditions there hold. It needs no minimum to maximum mantissa gap for that sum. It does require the half-unit rounding bound for the drive, which can depend on the actual minimum s. Neither estimate prescribes a new mantissa table.

The proof below works directly with the weighted recurrence and per-band budgets. The mathematical conversion still requires a genuine causal execution, the specified hard cutoff on exponents, a common raw scale within a band, contractive effective directions and exact decay between bands. The proof does not require a bound on untrusted code entries or an assumption on the empirical distribution of signals.

[F3750–F3754](../Akita/WeightedBand.lean) and the [axiom audit](../../bench/akita-opening-chain/results/weighted-band/axioms.log) give the transformed relation, direct prefix inequality, vector accounting, final discount and numerical conditions. The discount (1/λ²) is applied after the last read. Neither powers of the absolute exponent nor extra states need be computed in the inference.

[O0257](../observations/O0257-live-moment.md) found every nonzero miss of a full V moment on two rapidly advancing clocks. The two deterministic cutoffs cover them. A model with weak alignment and many nearly zero queries at a slow clock remains a reason to test a finer or alternative bound.
