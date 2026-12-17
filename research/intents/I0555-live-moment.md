---
id: I0555
from: [I0001, I0398, I0417, I0424, I0446, I0450, I0467, I0483, I0512, I0521, I0554, F2674, F2865, F3192, F3193, F3194, F3323, F3735, F3736, O0185, O0256, E03900, E03902, E03903, E03904, E03905, E03906]
keywords: [finite window, Gated DeltaNet, live state, energy balance, raw query, moment, Akita, integer lift]
---

# Can one value or innovation moment cover an entire recurrent head?

The [prime clock](I0554-prime-clock.md) makes every query after the last innovation on its row. A query is not an input of any future innovation. At an internal normalization one could therefore skip rounding the intermediate read Y. The [independent lift](I0446-radius-crossing.md) then needs an upper bound for the magnitude of the exact post-write query relative to its claimed divisor. An absolute worst case can be too loose for small signals, as seen on the [causal controls](../observations/O0256-prime-clock.md). Revisit the [finite-band estimate](I0467-band-energy.md) originally developed to count large writes.

## Stop inside a band

In the notation of I0467 consider completed bands 0,…,n−1. In the auxiliary mathematical history change only aₙ to −hₙ. No entry through n can change, and the last end is now zero. At r=511/257 and W=9 the contraction condition holds. Applying it through n gives

    Σ_{j=0..n} ‖xⱼ‖² ≤ Σ_{j=0..n−1} ‖yⱼ‖².

Sum arbitrary within-band spending estimates including the last partial band. The current state and cumulative spending are bounded by the cumulative drive allowance. Empty and skipped exponents cost zero. For a physical partial band the state is at its actual mantissa, without extrapolating to the end. The scale only decays between the entering boundary and the first write, between writes and from the last write to the selected instant in that band. Use mathematical boundaries at 257 and 511 even when no observation lands exactly there.

Use the actual interpreted key k=ρH/128 with ‖k‖≤1, feedback b=ρDU/M and drive v=(ρh/128)gV+δ, where δ is the realized signed rounding error of magnitude at most 1/2. The state in a single value channel is z=128P/M. Then b=v−⟨k,z⁻⟩ and z⁺=z⁻+kb. The two local accounting choices from F2674 and F3194 are

    ‖z⁺‖²        ≤ ‖z⁻‖² + v²
    ‖z⁺‖² + b²/2 ≤ ‖z⁻‖² + 2v².

The first gives the following bounds for q=Q/128, ‖q‖≤1 and l=M qᵀz⁺. The drive budget in the first inequality ranges over every channel and time included in the bound. For the second, use only one channel.

    ‖l‖ ≤ M (g√ΣV² + √N/2)
    |lᵢ|/M ≤ 64·65536.5,    |ρmᵢ|/M ≤ 65536 + 64·65536.5

The coordinate caps take at most 4096 rows with |Vᵢ|≤4096 and 0≤g≤16. In particular both fit the earlier 6400000 budget without a separate deletion charge. A whole-head V moment has at most 4096·128·4096²=2⁴³ units of energy. It needs an authenticated reduction over genuine values. It does not require knowing any query output.

## Whole-head sums in a single field element

The second choice gives Σ b² ≤ 4 Σ v². Since ρD≥2²⁰ and M≤2²⁵,

    Σ U² ≤ 32² · 4096 · 128 · 131073²
          = 9223512774880002048 < 2⁶⁴−59.

This exceeds the positive signed 63-bit range. Use unsigned canonical residues. A single field equation can expose the exact energy of any subset once all innovations are genuine. A fixed collection of blocks can thus cover many reads. Use Cauchy on the public live coefficients within each block and the triangle inequality between blocks. A large charge for a single head may include many terms with no influence on a particular read. Count the extra reductions and block indices, any unavailable directions and exceptional disclosures.

Both methods require independent lifts of the earlier operands and all causal hypotheses. An energy congruence alone cannot establish their authenticity. The conversion of the implemented clock into the within-band spending premises, support masks and local drive equations must be checked for each recurrence. This question concerns bounds and sufficient screens. It leaves the final normalization rule, security of the composition and quality of the changed model open.

[F3742–F3749](../Akita/LiveMoment.lean) and the [axiom audit](../../bench/akita-opening-chain/results/live-moment/axioms.log) prove terminal cancellation, live accounting, the gap and query estimate, the two norm conversions and the canonical lift, conditional on the stated local and summed budgets.

[O0257](../observations/O0257-live-moment.md) motivates using one value energy, the [raw clock discount](I0556-weighted-band.md) and a rare zero branch. Neither single moment sufficed on its own in that test. Keep the U approach available for cases with weak feedback and large V.
