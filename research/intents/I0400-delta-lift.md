---
id: I0400
from: [I0034, I0144, I0184, I0267, I0287, I0392, I0397, I0398, I0399, F1114, F1744, F1747, F2674, F2685, F2686, E02789]
keywords: [Gated DeltaNet, integer lift, causal induction, centered division, 64-bit field, floating point alternative]
---

# Does an uncommitted window force the intended integer quotients?

A worst-case sum of 2²⁰ independently chosen updates is unnecessarily pessimistic. At the first false quotient the earlier ones are valid. Combine that observation with [the column energy balance](I0397-delta-energy.md) to lift the modular checks of [the clock policy](I0399-delta-clock.md).

## One feasible arithmetic example

Use characteristic P=2⁶⁴−59, T≤2²⁰, W=12, H=32, L=128 and J=256. Bind 32≤s≤64, 0≤b≤256, |V|≤4096 and both ‖K‖,‖Q‖≤128. These are assumptions on a proposed integer procedure, with the query scaling absorbed in Q. They are not empirical bounds on either checkpoint. Check every signed quotient U and Y independently in [−2²³,2²³]. A standard signed 24-bit check suffices since it is a subset of this cap and the tighter honest bound below excludes +2²³.

For a claimed quotient u with integer numerator N and divisor D, check

    N − Du = e  modulo P,      −D ≤ 2e < D.

The divisor is Cₜ for Y and JCₜ for U, so 0<D≤2⁴⁰. Use a centered interval such as [I0267](I0267-shared-divisor.md) with appropriate digit sizes. F2687 accepts the equivalent real equation D(x−u)−e=Pz for x=N/D, z integer. If |x|≤6400000 then |D(x−u)−e|≤2⁴⁰(6400000+8388608+1/2)<P. Hence z=0 and the exact quotient is forced. Correct rounding stays inside the cap by F2688. No multiplicative inverse alone enforces this condition.

## Why the input to each quotient stays small

For one value channel put k=K/L, q=Q/L, β=b/J. Use the mathematical full prefix Z₀=0, Zₜ=Aₜ/pₜ₋₁ for positive t, with the candidate U even if dishonest. Put a=pₜ₋₁/pₜ or zero initially and c=p_{ℓₜ−1}/pₜ or zero when ℓₜ=0. By F2685–F2686 the actual pre-write and post-write columns are aZₜ−cZ_{ℓₜ} and Zₜ₊₁−cZ_{ℓₜ}, where

    |a|≤1,     |c|≤1/4096,     Zₜ₊₁=aZₜ+kUₜ.

Prove ‖Zᵢ‖²≤i·5760² by strong induction. The earlier bound gives |m|≤6291456 and |r|≤1536 for m=⟨k,aZₜ⟩ and r=⟨k,cZ_{ℓₜ}⟩. Thus |β(V−m+r)|<6400000. Lift U. Its value is β(V−m+r)+ε with |ε|≤1/2. The full prefix update equals the energy write driven by

    f = U+βm = β(V+r)+ε.

At β=0 the integer U vanishes. Otherwise β≥1/256 implies |ε|≤128β and |f|≤5760β. The added energy is at most 5760², closing the induction. Apply the same directional bounds to q and the new prefix to lift Y. F2693 covers all columns separately by instantiation and includes complete expiration ℓₜ=t.

## Scope of the result

The Lean proof assumes the exact congruences after reducing the band reads and checking all range, clock, normalization and scaling constraints. It takes real normalized data and integer quotients with an integer multiple of P. The correspondence to integer numerators uses I0399. The proof does not implement a clock table, establish a quality target or charge Akita arithmetic. In particular, a check on the aggregate field projection alone is probabilistic. Its error and all source checks still have to be accounted for. The long unwindowed prefixes Z appear only in the proof of the bound.

See [F2687–F2693](../Akita/DeltaLift.lean) and [axiom inspection](../../bench/akita-opening-chain/results/delta-lift/axioms.log).
