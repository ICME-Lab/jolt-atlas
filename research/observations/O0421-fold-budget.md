---
id: O0421
from: [I0809, O0419, F6596, F6597, F6598, F6612, E05743, E05746]
keywords: [joint opening, level widths, active blocks, tensor rounds, mathematical schedule, query price, Qwen3-4B]
---

# Reconstructing the mathematical opening budget

Run `python3 -B bench/akita-opening-chain/research/qwen3-4b/soundness/folds.py` from the repository. The [calculation](../../bench/akita-opening-chain/research/qwen3-4b/soundness/folds.py) joins the single row of the [catalog](../../qwen3-proof/native/joint.catalog) and the [logical work list](../../bench/akita-opening-chain/results/qwen3-4b/soundness/joint.csv) of O0419. The [output](../../bench/akita-opening-chain/results/qwen3-4b/soundness/folds.json) uses the mathematical pricing rules of I0809. In particular it uses neither the loss field nor the challenge-set bit label as a certificate.

The root has 1152 live blocks over three groups. The next six folds have 298, 68, 30, 13, 16 and 11, followed by seven at the terminal. The per-group plan multiplicities are each one greater than the corresponding live-block counts. Formula (188) counts 1595 indexed coordinates. The ordinary suffix has 149 range, 149 relation and 72 tensor rounds, with 42 other ordinary sites. Grouping the 37 direct norm rounds with the other 112 range rounds gives the seven widths 28, 24, 21, 20, 19, 19 and 18. Each ordinary charge computed from the stated stage degree and guard is at most one unit. Their unrounded sum at these degree ceilings is 1093671/4096 units. The coarser integer envelope of I0809 rounds each up separately.

The figures calibrate a mathematical schedule. The script does not assert that a native squeeze implements a uniform challenge, that a native transcript uses the paper's indexed addresses, that the prescribed filter is used by the native verifier or that the comparison advantages meet a given threshold.
