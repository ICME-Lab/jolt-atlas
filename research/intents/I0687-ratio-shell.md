---
id: I0687
from: [I0278, I0608, I0644, I0673, I0684, I0685, I0686, F1880, F1881, F4089, F4090, F4091, F4768, F4779, F4781, F4791, F4792, E04844, E04853, E04856, E04858, E04861]
keywords: [reachable code, integer RMS, half-open cell, triangular numbers, channel steps, signed endpoint, direction energy]
---

# Which integer directions can a normalized input produce?

The earlier norm bounds suffice for many projections but ignore the distribution of the integer outputs. Use the exact rounding cells of [the product grid](I0686-ratio-grid.md) in both directions. Allow all integer inputs and fix the steps mᵢ≥1 and target energy P/Q>0. Write

    S=Σmᵢ²hᵢ²,    L=Σmᵢ²|hᵢ|,    C=S−L,    U=S+L.

Is C≤P/Q≤U a complete description up to the signed half ties? Which vectors can be increased in absolute value, in a specified orthant, to reach this set? The latter question can remove U when optimizing a later partial sum. No claim of realizability from a particular embedding, model, fixed stabilizer or bounded input follows from unconstrained integer inputs.

## Exact image

[The local mixed term](../Akita/RatioShell.lean) is 2(qXᵢ−p mᵢhᵢ)mᵢhᵢ. Its absolute value is at most p mᵢ² |hᵢ|. The lower endpoint is strict on a negative word and the upper endpoint is strict on a positive word. Summing and applying the ratio equality gives the necessary conditions

    QC ≤ P ≤ QU,
    QC < P if any hᵢ<0,
    P < QU if any hᵢ>0.

[F4796–F4800](../Akita/RatioReach.lean) show that this is exact. Set p=2QL, q=1, e=P−QS and Xᵢ=mᵢ(p hᵢ+e sign(hᵢ)). Positive target energy forces L>0 under the conditions. The centered term sums to the required discrepancy, and the signed endpoints are just the rounding rule. At P/Q=2 in one unit-step coordinate only 2 and −1 are possible. The sign convention matters.

## Domination at fixed support

For a nonzero proposed h drop the upper test, retaining QC≤P with strictness if any hᵢ<0. [F4801–F4804](../Akita/RatioDown.lean) construct an attainable z with the same signs and zeros and |zᵢ|≥|hᵢ|. At equality take h itself. Otherwise use

    Xᵢ=mᵢ(2hᵢ−sign(hᵢ)).

At trial scale two, the maximum over all integer v of 2⟨X,m⊙v⟩−2‖m⊙v‖² is at most 2C. This follows from the [consecutive product](../Akita/MomentTail.lean), including when h is a rejected tie. Hence the certified scale is strictly below two. At that smaller scale, rounding can only reach or pass the proposed magnitude on each live channel. The zero coordinates stay zero. The construction supplies useful extremizers for a subsequent linear map without searching for inputs or iteratively filling spare energy.
