---
id: I0450
from: [I0397, I0398, I0399, I0400, I0417, I0423, I0424, I0446, I0447, I0448, I0449, F2687, F2791, F2793, F2863, F2865, F2867, F2868, F2869, F2870, F2871, F2872, F2873, F3047, F3065, E02951, E03157, E03180, E03181, E03182]
keywords: [Gated DeltaNet, RMSNorm, column budgets, discounted mass, scaled prefix, value quantization, causal lift, raw read, Akita]
---

# When do scalar write checks already bound a whole normalized read?

The [radius construction](I0446-radius-crossing.md) requires a joint bound on all raw read numerators, even if none are directly revealed. The [old induction](I0424-window-envelope.md) permits a norm of M=4800000 per channel. Applying it unchanged loses a factor √128 in the norm. A projected value-energy cap at every time would work in principle but it is an extra inference restriction. Start with the existing scalar box.

## Charge a fraction of the original energy

Take one value column. Give it a share c² with 0<c≤1. Keep the original prefix x, deletion r, key k and innovation u. The normalized clock still gives a nonnegative attenuation a, a gate b in [0,1] and discounted mass S′=a²S+b. Let h≥1 be the gain used in the scalar proof. Take

    h²S ≤ c²·2²⁰,     h²(1+a²S) ≤ 2²⁰.

Use cA as the deletion allowance, where A=M H/(2^W s) is unchanged. When the deletion equals d times an earlier prefix and |d|M≤A, the bound cM on that prefix gives cA. Both cutoff transition inequalities in F2873 scale by c. All the clock hypotheses are the same. Apply F2868 directly to the actual integer u at this smaller deletion allowance.

For closure scale x, r and the unexpired comparison state by 1/c in the analysis only. F2867 now applies with gain h/c and the old allowance A. Rescaling back bounds both the full and live column by cM. A query of norm at most one therefore has a raw read of squared magnitude at most c²M². F3067–F3068 prove this by strong induction including every earlier deletion. There is no rounded output read in this induction.

## Uniform or proportional shares

For a monotone positive clock and gates at most one, F3069 permits the horizon test h²T≤c²·2²⁰. The [grouped gate-mass bound](I0417-delta-innovation.md) can use h/c when a worst-case count is too large. It is enough to establish both displayed conditions. A large number of nearly unit writes with little decay can violate the first.

With 128 equal shares and the original box |v|≤4096, take h=g and c²=1/128. Then g²T≤8192 suffices. Examples include T=8192 at g=1 or T=2048 at g=2. Also keep G=g sᵥ between 512 and 2²⁰ and enforce the clock and read scales of [I0447](I0447-radius-digits.md). These are examples in the feasible region of this proof.

For channel j with a fixed input limit Vⱼ, choose any hⱼ≥1 such that gVⱼ≤4096hⱼ. In the scalar proof substitute v′=gv/hⱼ. The product hⱼv′=gv is exact. F3070 does not rescale a stored code, an observable or a rounded innovation. For a common upper bound S* on discounted mass, F3071 uses

    H₂=Σⱼ hⱼ²,     cⱼ²=hⱼ²/H₂,     S* H₂≤2²⁰.

A fixed upper bound on each Vⱼ may come from a declared clipped range, a model-specific argument or separate verification. If the bounds come from observed data, the reader must still authenticate them. A proof cannot rely on sampled maxima. A single outlier in each different column can make this box method unnecessarily conservative.

## Connection to the integer rule

For a common D in [2³⁹,2⁴⁰] divisible by 2²², bind the true causal numerator Xⱼ so that Xⱼ/D equals the live directional read. Summing the squared bounds with Σcⱼ²≤1 gives ΣXⱼ²≤(M·2⁴⁰)². Add the [stabilizer](I0447-radius-digits.md). F3072–F3073 now ensure existence and uniqueness of the reduced [pivot certificate's output](I0449-radius-pivot.md). See the [Lean statements](../Akita/RadiusEnvelope.lean) and [axiom checks](../../bench/akita-opening-chain/results/radius-envelope/axioms.log).

The uniform case needs no separate per-time value norm certification. It can still require a change to the desired value scale or gain. A discounted sum of actual input energies could avoid channel maxima at long horizons. Neither argument here establishes the quality of a recurrent model or authenticates its actual query and clock. The [direction error bound](I0448-radius-direction.md) applies only to the same augmented input.
