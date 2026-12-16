---
id: O0141
from: [I0392, I0399, I0400, I0401, I0406, I0415, I0416, I0417, F2762, F2787, F2788, F2790, F2791, O0140, E02888, E02890, E02891]
keywords: [Gated DeltaNet, quantization, innovation, gate placement, error accumulation, synthetic test, refined output]
---

# Applying the gate after integer rounding on 23 constructed paths

Use the [same paths](O0140-carry-paths.md), one value column, 128 key coordinates, query equal to the key, 4096 updates and no expiration. Compare the previous rounded gated write and the [rounded innovation](../intents/I0417-delta-innovation.md) at matched refinement g=1,4,16. Compare each to the same unrounded double recurrence using identical input codes and clock. Report errors in original value units. The script checks divisibility remainders and translation at signed ties as well as the running discounted error bound. It reproduces every previous plain peak and changed-read count at g=1.

For each g, 21 paths have both smaller peak state error and smaller read RMS with the new order. Inactive and saturation tie. Some peak state errors are

| path | previous g=1 | new g=1 | previous g=16 | new g=16 |
| --- | ---: | ---: | ---: | ---: |
| dead | 127.0000 | 0.4961 | 7.9375 | 0.0310 |
| orthogonal | 179.5453 | 0.6418 | 11.1655 | 0.0065 |
| resonance | 0.7495 | 0.2466 | 0.2505 | 0.0305 |

The change does not dominate every measure. On circle_ordinary at g=16 state RMS went from 0.02212 to 0.02832. The maximum absolute code reached 65536 and the largest stored prefix coefficient reached 15119025811610. The refinement widens state representation and moves precision into the input of the next operation. No model activations, quality task, expiration stress or proof timing enter this experiment. The path counts describe this fixed set of examples.

See [reproduction](../../bench/akita-opening-chain/research/innovation-paths/README.md) and [all 138 rows](../../bench/akita-opening-chain/results/innovation-paths/results.csv).
