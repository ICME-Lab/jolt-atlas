---
id: O0159
from: [I0001, I0399, I0406, I0417, I0422, I0423, I0424, I0430, F2853, F2857, F2932, F2937, F2938, F2941, O0146, O0147, O0148, E02999, E03000, E03001, E03002]
keywords: [Gated DeltaNet, retention, effective memory, clock, expiration, bias-only, Qwen3.5-9B, Qwen4-35B-A3B]
---

# Two more mantissa bits reduce the combined allowance at both horizons

Hold 2^W H=131072 as in [the divisor construction](../intents/I0423-window-radix.md). With the [compact clock](../intents/I0422-compact-clock.md) use 16-bit midpoint phases and vary W from 5 to 12. For each of the 1728 learned bias pairs from [O0146](O0146-qwen-gates.md) set both gate projections to zero and use b=1/2. The base decay uses the original non-integer bias. Compare a common sequence of arbitrary unit-bounded keys and values of absolute size at most one. Isolate decay and expiration. There are no input or innovation rounds in this comparison beyond constructing the clock.

Compute [the terminal energy allowance](../intents/I0430-retention-energy.md) in two parts. The first bounds the change across full trajectories by the Euclidean difference in retention weights times √(1/3). The second bounds the finite-window feedback error by the matched prefix allowance, charging zero until a write actually expires. Divide their sum by the reference energy radius. This denominator is an upper bound on reference state norm. Even a state of zero norm can have a positive radius.

| Model | Steps | Mean W=12 H=32 | Mean W=10 H=128 | Worst head W=10 H=128 | Mean W=9 H=256 |
|---|---:|---:|---:|---:|---:|
| 9B | 4096 | 0.008071 | 0.003626 | 0.006968 | 0.004419 |
| 9B | 1048576 | 0.008246 | 0.004167 | 0.007053 | 0.005323 |
| 35B | 4096 | 0.008076 | 0.003650 | 0.007400 | 0.004366 |
| 35B | 1048576 | 0.008369 | 0.004072 | 0.006829 | 0.005209 |

The [eight-way sweep](../../bench/akita-opening-chain/results/retention-energy/summary.csv) selects W=10 by both the mean and the maximum combined allowance in all four cases. At the long horizon on the 35B model, W=10 pays 0.001942 for the full trajectories and 0.002129 for expiration on average. By comparison W=12 pays 0.007825 and 0.000543. The alternative rule of simply zeroing expired coefficients favors W=9 by mean. That rule ignores the effect of prior deletions on intervening feedback.

See [per-head values](../../bench/akita-opening-chain/results/retention-energy/heads.csv) and [the calculation](../../bench/akita-opening-chain/research/retention-energy/README.md). This tests a controlled input to the two gates. It does not test real attention states, inference quality, or run a prover. The table sizes and upper bound on the divisor stay fixed. Window-dependent proof and inference costs may still change.
