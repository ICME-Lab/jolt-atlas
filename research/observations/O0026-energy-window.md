---
id: O0026
from: [I0162, F0811, F0813, F0814, F0815, F0819, F0820, O0024, O0025]
keywords: [weighted Gram matrix, sumcheck, delayed binding, residual stream, RMSNorm, signed accumulation, Qwen3-0.6B]
---

# Three delayed bindings reduce both inclusive reductions on the full requests

The [eight paired cases](../../bench/akita-opening-chain/results/energy-window/windows.csv) use the same M3 Pro, four Rayon workers, partial Metal acceleration, full retained projections and Q10 requests as [O0025](O0025-residual-views.md). The control uses the shared signed source. The new prover spends 665,321,472 small products and 53,747,712 signed weighted coordinate products at height 1,024 to construct the quadratic parts. Both provers use the same unmodified Akita package. [Every set of 16 public files matched](../../bench/akita-opening-chain/results/energy-window/paired.csv).

| Case | State forms before / after s | Attention reads before / after s | Whole process before / after s |
| --- | ---: | ---: | ---: |
| p54 | 0.115 / 0.036 | 0.140 / 0.068 | 9.01 / 9.35 |
| p216 | 0.458 / 0.131 | 0.541 / 0.239 | 17.73 / 16.79 |
| wiki00 | 1.850 / 0.493 | 2.285 / 1.013 | 63.11 / 60.21 |
| p1001 | 1.846 / 0.495 | 2.294 / 1.021 | 67.87 / 65.19 |

The p1001 state time includes 156 ms for the window and 113 ms for the reread. The attention time includes 110 ms for the window and 33 ms in the third binding step. Across the five height-1,024 cases the median paired reductions were 1.351 s on state forms, 1.273 s on attention reads and 2.63 s on whole processes. Full-height process savings ranged from 2.40 to 2.90 s. These are single runs in separate processes, including tracing but excluding ordinary token generation. The p54 whole process took longer despite both measured subclocks falling.

The first restored residual table shrank from 1,434,451,968 to 358,612,992 bytes. The Q/K table was already delayed through the third challenge at full height. Process peaks on the five long runs changed between −127,762,624 and +79,494,976 bytes. The larger logical table saving occurs late in the proof. The [p1001 phase data](../../bench/akita-opening-chain/results/energy-window/compare.csv) still charge 9.18 s for the attention range trees, 4.88 s for the fractions and 5.42 s preparing attention planes. None of these clocks is covered by the window.
