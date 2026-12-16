---
id: O0157
from: [I0001, I0327, I0340, I0406, I0425, I0426, I0427, F2885, F2903, F2907, F2913, O0128, O0154, O0156, E02983, E02994, E02995]
keywords: [Akita, opening payload, padded data, signed trace, shifted window, Qwen3-0.6B, GQA, recipient costs]
---

# One polynomial suffices for most 17-bit calibrated gaps and the list can be very short

Take one request at a time. Reprice the [fixed units](O0154-grid-transfer.md) and [calibrated units](O0156-unit-calibration.md) with the [public exception list](../intents/I0340-window-cost.md). At each [capacity endpoint](../intents/I0427-bucket-end.md) count early row words, the late gap table, public scalars, list and headers. Minimize padded bytes produced for these components. Use a separate recipient estimate that adds two Akita commitments and opening payloads to the public data. The two quantities have different minima.

Eight requests at 1024 tokens each give these [results](../../bench/akita-opening-chain/results/unit-cost/summary.csv). List items and body bytes are totals over all eight requests. The last two columns are means per request.

| Unit plan | List items | Body bytes | Padded bytes | Recipient bytes |
|---|---:|---:|---:|---:|
| 26/16 | 0 | 0 | 4194448 | 146198 |
| 28/16 | 6 | 21 | 4194450.625 | 146200.625 |
| 32/16 | 1646 | 5764 | 4195168.5 | 146918.5 |
| 40/16 | 1081726 | 3921260 | 4684605.5 | 636355.5 |
| Layer 17 | 0 | 0 | 4194416 | 146166 |
| Group 17 Q10 phase | 1 | 4 | 4194416.5 | 146166.5 |

All these selected plans use two early polynomials and one late polynomial. At 40/16 suppressing the list by increasing the domain instead gives 6553744 padded and 148962.25 recipient bytes. At length 2048 all eight 40/16 cases prefer two late polynomials by padded price. Group 17 Q10 phase still uses only one late polynomial with 89 positions and 335 list bytes over the eight requests. At this length 32/16 incurs 20047 shifts and 75179 list bytes. At 26/16 there are none.

The [six-unit fold](../intents/I0426-unit-columns.md) accounts for 96 bytes of scalars. The older one-unit scheme here uses 128. A one-unit fold could also reduce that charge. The observed list effect survives changes in that fixed overhead. At 1024 replacing 32/16 with group 17 Q10 phase saves only 720 list bytes on average out of more than 4 MiB of padded data. The late shape stays fixed. A large drop in exceptional positions need not buy a large reduction of the proof.

The [replay](../../bench/akita-opening-chain/research/unit-cost/README.md) checks 360 request cases against archived traces. This estimate permits public displacements and assumes a common read in each group. It omits occurrence reductions over every causal pair, final terminals, fresh divisor and phase prices, fixed model data, local fold workspace and the rest of inference. These numbers give neither timing nor peak memory.
