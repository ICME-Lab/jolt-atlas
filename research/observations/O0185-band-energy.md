---
id: O0185
from: [I0417, I0423, I0424, I0431, I0464, I0467, F3188, F3192, F3193, F3194, F3195, O0160, E03318, E03319, E03320, E03321]
keywords: [Gated DeltaNet, expiration, hard window, integer counterexample, mantissa, conditional moments, Qwen3.5-9B, Qwen4-35B-A3B]
---

# A hard clock cutoff defeated the new energy estimate in 59 positions

Use W=9, H=256, a single normalized coordinate, gate and gain one and zero initial state. At each exponent 0 through 28, visit mantissa 256 with value zero then 511 with alternating +4096 and −4096, starting positive. End at exponent 29, mantissa 256, value zero. For the current clock Pᵢ and exponent eᵢ use

    mᵢ = Σ_{j<i, eᵢ−eⱼ≤9} (Pⱼ/Pᵢ) Uⱼ,     Uᵢ = floor(Vᵢ−mᵢ+1/2).

The [full trace](../../bench/akita-opening-chain/results/band-energy/counterexample.csv) gives both integer numerator and denominator after cancellation of common factors of the head normalization and gate scales. The cumulative column is Σ(Uᵢ²+2mᵢUᵢ). Recomputing it as a double sum on the symmetric kernel of Pmin/Pmax over the same window gives exactly −62947911/2044. A negative result is possible even for true integer innovations. This contradicts universal nonnegativity for this mantissa set. It does not contradict the [integer lift](../intents/I0424-window-envelope.md) or show that a model realizes this sequence.

The [grid](../../bench/akita-opening-chain/results/band-energy/grid.csv) includes 64 such full exponents and one terminal position for each tested setting. At W=9, M=511 gives −9605753919/8176 and M=510 gives +12354804659/4080. Only the [sufficient condition](../intents/I0467-band-energy.md) gives a guarantee beyond tests. The 59-position example is the shortest found in the terminating alternating family at the specified constants. It is not a minimum over all inputs.

## Matched clock comparison

The [second experiment](../../bench/akita-opening-chain/research/band-energy/README.md) reproduces every saved original moment from [O0160](O0160-feedback-gram.md). Keep all 1,728 bias-only heads at 4096 steps with the same two paired random inputs, independent unit coordinate keys at dimension K and fair signs for values, gate 1/2 and no innovation rounding. Compare four tables. For an interval [L,M] and phase midpoint f, use the nearest entry to L·2ᶠ among integers L through M and the next exponent's L. Ties go up. The original uses [H,2H] and keeps 2H in the old exponent. The canonical variant uses [H,2H−1]. It preserves each clock but can change the age of a write. The other two fit the contraction condition by changing one end of the interval.

| W=9, K=128 | Original [256,512] | Canonical [256,511] | Lower maximum [256,510] | Higher minimum [257,512] |
|---|---:|---:|---:|---:|
| 9B mean relative RMS | 0.00142953 | 0.00142902 | 0.00143580 | 0.00143117 |
| 9B maximum | 0.00275849 | 0.00275838 | 0.00275839 | 0.00273824 |
| 35B mean relative RMS | 0.00141543 | 0.00141703 | 0.00142331 | 0.00142585 |
| 35B maximum | 0.00269210 | 0.00269210 | 0.00267779 | 0.00264565 |

Across [all tested W from 5 to 12](../../bench/akita-opening-chain/results/band-energy/moments.csv), each table's lowest mean remains at W=9 for K=16 and 128 and W=8 for K=1 on both sets of heads. At W=9,K=128 the two constrained tables increase the mean by less than 1% relative, while an individual head can worsen by about 0.00145 absolute. These are moments of a particular independent-input model. No end-to-end model quality, accuracy tolerance, eligibility or prover throughput has been measured.
