---
id: O0183
from: [I0147, I0432, I0443, I0446, I0448, I0449, I0452, I0463, F3171, F3172, F3174, F3175, F3176, F3177, F3178, F3179, O0005, O0169, O0181, E03277, E03278, E03281, E03289, E03290, E03291, E03292, E03293, E03294]
keywords: [Qwen3-0.6B, frozen residual, RMSNorm, radius crossing, high digit, signed threshold, previous code, direction error]
---

# Linear radius crossing improves the worst normalized component on the frozen panel

Use the nine [archived Q10 trajectories](../../bench/akita-opening-chain/results/normal/residual.csv). There are 7438 positions, 28 post-attention states per position and 1024 real coordinates per row. Form the raw proxy Y=4096X from the already rounded reference state X. Keep X fixed in all arms. Derive c from the checked [v16 scales](O0169-virtual-mlp.md). Compare h/(64c) with 64X/√(4ΣX²+4295) on each coordinate. The v16 control uses its original floor reciprocal. The other three controls use the [unit-step search](../../bench/akita-opening-chain/research/curved-cell/README.md). The predictor uses the previous quadratic code only on coordinates with current and previous c both one. No other change feeds back.

| Normalization | RMS error | Mean error | First position RMS | Peak absolute error | High digit share |
|---|---:|---:|---:|---:|---:|
| v16 | 0.00474350 | −0.00001927 | 0.0318471 | 1.97876 | n/a |
| Linear crossing | 0.00450724 | −0.00000226 | 0.0045118 | 0.02128 | 62.74% |
| Quadratic | 0.00724232 | −0.00049239 | 0.0055683 | 0.89764 | 64.13% |
| Quadratic with previous code | 0.00556767 | −0.00018850 | 0.0052953 | 0.89764 | 64.18% |

All rows passed within the tested divisor limits without reaching the lower clamp. Only the non-pivot real cells at positive stride contribute to the high digit numerator. A separate code range still applies to the linear control. These are logical counts, prior to padding or verification of packing.

The [pooled errors](../../bench/akita-opening-chain/results/curved-cell/summary.csv) hide a substantial layer effect. In the first three layers the previous-code RMS is 0.010942 against 0.004513 for linear. In the last three they agree to within 0.000001. The [layer records](../../bench/akita-opening-chain/results/curved-cell/layers.csv) include hashes of the real signed codes. Search, interval, pivot and high digit checks run on every candidate row. The [local proofs](../intents/I0463-curved-cell.md) have a narrower scope.

The first-position direction improves under linear crossing, but the result does not establish a model-quality improvement or a faster proof. In particular Y here omits the low O bits and the next update does not use Y. Test the complete arithmetic on fixed prompt and answer pairs before promoting it.
