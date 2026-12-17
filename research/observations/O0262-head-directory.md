---
id: O0262
from: [I0419, I0457, I0474, I0545, I0559, I0562, F3122, F3251, F3785, F3786, F3787, F3788, F3789, F3790, F3791, F3792, F3793, F3794, O0235, O0258, O0260, E03944, E03945, E03946, E03947, E03949, E03950]
keywords: [head projection, Qwen3-0.6B, Gram matrix, root directory, signed rounding, energy interval, upper cutoff]
---

# An FFN estimate certifies all 2,016 query and key projection blocks

Check the [three actual registrations](../../bench/akita-opening-chain/results/head-directory/heads.csv) at all 28 layers, 16 query heads and eight key heads. The conditional input radius is 32786, 8209 or 7793. Each head has 128 rows of 1024 integer weights with folded gains and shifts restored. The [integer certificate](../intents/I0562-head-directory.md) adds six for the complete vector of rounding errors after division by 65536. The upper endpoint in z=128 floor√(32S+4295) is 2147450881. The table shows maxima and counts of sufficient bounds above that endpoint, never a count of failed forward passes.

| Grid | Separate coordinates | Over | Absolute Gram rows | Over | Gram squares | Over |
|---|---:|---:|---:|---:|---:|---:|
| once24 | 5027483904 | 111 | 2362678016 | 1 | 1873275648 | 0 |
| 256 | 5035151104 | 111 | 2366281856 | 1 | 1876132096 | 0 |
| 243 | 5035709696 | 111 | 2366530944 | 1 | 1876337792 | 0 |

All three final maxima occur in layer 26, query head 5, counting from zero. The unit-weight specialization of [the FFN bound](../Akita/FFNGram.lean) suffices for every head at its registered input bound. This resolves a discrepancy between the earlier explicit high fallback and an evaluator that continues shaping. The energy, the bound on H, registration and signed projection rounding must still be established. A true small z still takes the direct branch.

[Enumeration](../../bench/akita-opening-chain/results/head-directory/directory.csv) gave 447 direct bins and 179,969 interior bins. Together they cover exactly the integers in [0,8795825637226). There are 65,702 bins shorter than 65536. The widest spans 536,854,560 energies. Both ends and the first outside values agreed with the executable shift propagation, including transitions between bands. The two-membership encoding changes the label size and computation. No proof-time gain was measured. See [summary](../../bench/akita-opening-chain/results/head-directory/summary.csv) and [reproduction](../../bench/akita-opening-chain/research/head-directory/README.md).
