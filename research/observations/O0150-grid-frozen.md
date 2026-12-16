---
id: O0150
from: [I0327, I0406, I0412, I0413, I0414, I0418, I0419, F2798, F2799, O0137, O0142, O0143, O0145, O0149, E02940, E02941, E02945]
keywords: [Qwen3-0.6B, Softmax, weighted variance, fitted gains, rotary embedding, QK normalization, score gap, calibration]
---

# Weighting the score error by the original attention changes the comparison

Freeze the pre-normalization Q/K projections of r14p10 on four 512-token WikiText-2 raw validation prefixes at 2048+20000i for i from 0 through 3. Use the last 32 queries, 28 layers, 16 query heads and all visible keys. This gives 57344 rows and 28471296 pairs. Compare with original BF16 gains and real RMS and rotations applied to those integer projections. The 22 alternatives include a reciprocal-only control. The [procedure](../../bench/akita-opening-chain/research/grid-frozen/README.md) matched r14p10 outputs and checked a subset via F2798–F2799.

| Representation | Coefficient-only error | Centered score MSE | Probability-weighted variance | Real attention KL | Changed maxima |
|---|---:|---:|---:|---:|---:|
| Q14 reciprocal control | — | 0.00000082 | 0.00000072 | 0.00000036 | 17 |
| Joint 10 | 0.021226 | 0.005763 | 0.003088 | 0.001523 | 838 |
| Q5/Q5 | 0.025953 | 0.007833 | 0.002871 | 0.001415 | 751 |
| Q10/Q4 | 0.044399 | 0.013715 | 0.002433 | 0.001240 | 746 |
| Joint 10 refit | 0.011739 | 0.004159 | 0.001301 | 0.000635 | 459 |
| Q8/Q10 | 0.001386 | 0.00008408 | 0.00004757 | 0.00002382 | 97 |
| Q8/Q10 refit | 0.000766 | 0.00004020 | 0.00001470 | 0.00000734 | 49 |
| Direct Q8/Q10 | — | 0.00008384 | 0.00004736 | 0.00002371 | 101 |
| Shaped Q8/Q10 | — | 0.00008381 | 0.00004738 | 0.00002372 | 101 |

The [coefficient-only comparison](O0143-phase-gram.md) and the centered score MSE rank joint 10, Q5/Q5, Q10/Q4 in that order. Actual attention KL gives the reverse order on each window. The reference-weighted variance agrees with KL on this comparison and matches the direction of [the earlier downstream screen](O0142-grid-attention.md). Indeed the exact KL is log Eₚ exp(δ−Eₚδ), where δ is the score error and p the original attention. Half the variance is the quadratic approximation. Large individual errors and changes in later layers need separate checks.

With shifts 5/7, 108807 raw gaps reached 65536 across 2868 rows and 173 of 448 layer-head pairs. Four pairs account for 63.04% and the leading 16 for 91.24%. The 7/7 alternative gave no such gaps while changing 1575 maxima compared with 923 for 5/7. This concentration may differ at other lengths or when the whole model uses the altered arithmetic.

See [all summaries](../../bench/akita-opening-chain/results/grid-frozen/summary.csv), [head results](../../bench/akita-opening-chain/results/grid-frozen/heads.csv) and [input identifiers](../../bench/akita-opening-chain/results/grid-frozen/inputs.csv). The reference here is local. The probe never resubstitutes a changed activation into the following layer.
