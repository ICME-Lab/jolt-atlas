---
id: O0116
from: [I0125, I0144, I0277, I0278, F1861, F1868, F1869, F1877, E02268, E02269, E02270, E02271]
keywords: [Qwen3-0.6B, zero plateau, alignment, row maximum, block cover, marked quotient, matched bins]
---

# A zero marker across 716 million Q10 pairs and the limits of squared bounds

[The reconstruction](../../bench/akita-opening-chain/research/moment-tail/README.md) uses archived hints, the actual Q10 integer transformations and the [previous quotient counts](../../bench/akita-opening-chain/results/attention/quotient.csv). The five inputs have overlapping prefixes. Every marked and unmarked exponential bin matched the original across 716495808 causal pairs. The 1497216 rows each had one marked zero. A second tied maximum on wiki23 remained unmarked. [Per-head data](../../bench/akita-opening-chain/results/moment-tail/heads.csv) identify the actual maxima, ties and diagonal offsets.

[The block screen](../../bench/akita-opening-chain/results/moment-tail/summary.csv) partitions the causal prefix into full aligned groups of eight. It uses the square bound before the triangular refinement. On p1024, 208273568 of 235110400 weights were zero. The counts narrow under the following conditions.

| Condition | Blocks |
|---|---:|
| All complete eights | 29188096 |
| All eight weights zero | 20223479 |
| Optimal real square center | 15160455 |
| One of 23 integer centers per block | 14537727 |
| Grid plus exact row-specific lift | 8885648 |
| Grid plus uniform head lift | 2385278 |
| Uniform lift and one of nine centers for each head | 1491271 |

The row-specific count was 9341080 on pmax and 8472200 on wiki23. The results assume authentic input vectors, exact maxima and correct coverage choices. The cost to prove the bounds, transmit the choices, restore the explicit pairs and open the modified trace was not measured. High sparsity in ordinary inference did not by itself yield the same reduction in proof data.
