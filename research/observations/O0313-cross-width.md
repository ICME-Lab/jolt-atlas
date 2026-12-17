---
id: O0313
from: [I0608, I0609, I0584, F4085, F4086, F4087, F4088, F4090, F4091, F4093, F4094, F4095, F4096, F4097, F4098, F4104, F4105, F4110, F4121, O0132, O0300, O0306, E04298, E04299, E04300, E04301, E04307, E04311, E04312]
keywords: [Qwen3-4B-Instruct-2507, Qwen3.5-0.8B, Qwen4-35B-A3B, signed carry, RMSNorm, model opening, storage budget]
---

# A squared radius and a short carry directory transfer across widths

The [pinned text configurations and reference code](../../bench/akita-opening-chain/results/qwen35-transfer/sources.csv) give these [shapes](../../bench/akita-opening-chain/results/qwen35-transfer/shape.csv). Text, fixed tokens and a fresh sequence are the intended domain. Include all predictions requested by the user. Exclude images, speculative decoding, n-gram extensions and cache handoff from this comparison.

| Model | Width | Dense FFN | Full layers | Full Q / KV × dim | Recurrent layers | K / V × dim |
|---|---:|---:|---:|---|---:|---|
| Qwen3-0.6B | 1024 | 3072 | 28 | 16 / 8 × 128 | 0 | |
| Qwen3-4B-Instruct-2507 | 2560 | 9728 | 36 | 32 / 8 × 128 | 0 | |
| Qwen3.5-0.8B | 1024 | 3584 | 6 | 8 / 2 × 256 | 18 | 16 / 16 × 128 |
| Qwen4-35B-A3B | 2048 | routed | 10 | 16 / 2 × 256 | 30 | 16 / 32 × 128 |

Ordinary Qwen3 RMSNorm uses the supplied gain. Both newer text decoders use 1 + weight there, and a literal gain before the SiLU multiplier inside the gated recurrent norm. Qwen3.5 has 288 recurrent head states. The analogous Qwen4 count is 960. Repetition of Q and K does not identify the two clocks, innovations or post-write states.

## Signed words

For the candidate fixed-point rule use A = n k², E > 0 and half-up ties. The [integer crossing](../Akita/SquaredRadius.lean) at d is nonpositive and a predecessor witness, if required, is strictly positive. At the passing code h, Σ|hᵢ|(|hᵢ|−1) < A. Each excursion from [−32768,32767] spends at least 32768·32767. Thus at k = 1024, widths 1024, 2048 and 2560 need at most 1, 2 and 2 corrections. With the same widths at k = 256 none are needed. At n = 128 and k = 2048 none are needed either.

The [synthetic examples](../../bench/akita-opening-chain/results/qwen35-transfer/sharp.csv) attain all three Q10 upper bounds with the proposed prefix stabilizer n·4295·2³⁶. Use the listed prefix and pad by zeros. At width 2560, d = 65537 gives h = (32768,32768,18998,0,…). Even the same h has a positive score at 65536. This is an existence check on integer inputs. No checkpoint trajectory was sampled.

Keep one word and include every signed carry times 65536 in linear reads and both the cross and square terms in the energy. The [modular lift](../Akita/WideDirection.lean) needs an independent bound |xᵢ| ≤ 2⁶², checked word and digit intervals and shared values across all equations. The [converse](../Akita/DirectionExists.lean) also assumes a passing endpoint. A bound on carry count does not cap predecessor changes. At an internal crossing, the [RMS bound](../Akita/DirectionDistance.lean) is 1/(2k) + 1/16384 for the same input and a continuous stabilizer within half an integer unit. The rounded prefix coefficient 4295 defines an effective variance 4295/2³² here. Compare against that value for this bound. Replacing it by the checkpoint epsilon 10⁻⁶ needs a separate adjustment.

## Static model sizes

Use [large rectangular projections](../../bench/akita-opening-chain/results/qwen35-transfer/tiles.csv) each split into squares of side 512, counted as signed 16-bit slots. The two-face rule uses Gate, U, U₁, D and D₁ as in the [current converter](../../qwen3-proof/prepare.py). One pair uses Gate, U and D. Count the tied vocabulary once.

| Large rectangles | Qwen3-0.6B | Qwen3-4B | Qwen3.5-0.8B |
|---|---:|---:|---:|
| Full attention | 672 | 3600 | 168 |
| Delta projections | 0 | 0 | 720 |
| Tied vocabulary | 594 | 1485 | 970 |
| Total tiles with one pair | 2274 | 15345 | 2866 |
| Total tiles with both faces | 2946 | 22185 | 3538 |

Include Q, K, V and O in full attention and the extra output gate inside Q for 0.8B. Count Q, K, V, Z and O for Delta. Exclude the two small gate projections, depthwise convolution, norms, shifts, codebooks and exceptional entries. At side 1024 the 0.6B count reproduces the 737 physical planes of O0300. For 4B both faces at side 1024 cost 7,263,485,952 slots compared with 5,815,664,640 at side 512. There is no inner padding on the 4B blocks at 512.

A capacity of 2³⁰ coefficients holds 4096 of these smaller tiles. With four such capacities, the one-pair 4B layout leaves room for 103 complete extra pairs of panels of 512 hidden channels. Five allow 513 and six cover all 684. Capacity alone ignores projection alignment, actual Akita openings, the effects of more commitments, security costs, runtime and quality. The [reproduction](../../bench/akita-opening-chain/research/qwen35-transfer/README.md) uses no trained weights.
