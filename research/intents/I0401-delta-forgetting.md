---
id: I0401
from: [I0392, I0396, I0397, I0398, I0399, I0400, F1114, F2673, F2674, F2675, F2676, F2685, F2686, F2693, E02787, E02793]
keywords: [Gated DeltaNet, forgetting error, nonexpansive map, quantization error, sliding window, geometric bound]
---

# Does the cost in accuracy of expiring writes grow with the sequence?

Separate expiration, clock precision and rounding. For one channel of [the integer clock](I0399-delta-clock.md), set Zₜ=Aₜ/pₜ₋₁ as in [the causal lift](I0400-delta-lift.md). Let M bound all ‖Zₜ‖. M can depend on the run. Fix the actual signed update errors εₜ with magnitude at most 1/2 in value-code units. First compare to an unexpired trajectory using exactly those errors as exogenous additive drives. Recomputing rounding on that second trajectory could yield different errors.

## An allowance per distinct exponent

Index the first completed step by 1. Start x₀=y₀=r₀=0. In unnormalized clock units define

    rₜ₊₁ = A_{ℓₜ},     xₜ₊₁ = Aₜ₊₁ − rₜ₊₁,     fₜ = pₜ(βₜ Vₜ+εₜ),
    xₜ₊₁ = write(xₜ−(rₜ₊₁−rₜ), kₜ, βₜ, fₜ),
    yₜ₊₁ = write(yₜ, kₜ, βₜ, fₜ).

Here write(z,k,β,f)=z+k(f−β⟨k,z⟩). With β≥0 and β‖k‖²≤1 the difference contracts for a common drive by F2695. Let a₀=0 and aₜ₊₁=2^nₜ H M/2^W. Each omitted prefix has norm at most aₜ₊₁ because its last exponent is at most nₜ−W−1 and its mantissa at most 2H. If none was omitted the prefix is zero.

During a constant exponent the omitted prefix stays fixed. Otherwise the allowance at least doubles. If the previous discrepancy was at most 3aₜ, a jump gives at most 3aₜ+aₜ+aₜ₊₁≤3aₜ₊₁. No charge is proportional to the number of tokens at the same exponent. After normalizing,

    ‖xₜ₊₁/pₜ − yₜ₊₁/pₜ‖ ≤ 3 M / 2^W.

At W=12 the multiplier is 0.000732421875 of a uniform prefix bound. It is not a relative error on the actual read. In particular the conservative M=6291456 from I0400 gives 4608 code units, too loose to infer useful output accuracy from that example.

## Compare to a real reference

For the same clock and fixed keys, gates and values, removing ε from the unexpired trajectory costs at most the square root of Σ_{βₜ>0} εₜ²/βₜ by F2675. At zero gate the accepted error is zero. For a different clock use F2676 with the ideal clock divided by the emitted clock and combine the two drive errors before squaring. Query projection costs the query norm factor plus final rounding. An error in keys, gates, logits or a model-dependent choice of the next input requires its own analysis. These inequalities separate the mathematical cost of a short window from any empirical quality claim.

See [F2694–F2697](../Akita/DeltaForgetting.lean) and [axiom inspection](../../bench/akita-opening-chain/results/delta-forgetting/axioms.log).
