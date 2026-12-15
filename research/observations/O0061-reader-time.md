---
id: O0061
from: [I0197, F1270, F1271, F1272, F1273, F1274, O0042]
keywords: [attention verifier, shared time factors, terminal weights, factored heads, Qwen3-0.6B, Akita]
---

# Collapsing repeated head weights saved verifier time on long prompts and long replies

The [four-order reader test](../../bench/akita-opening-chain/research/score-options/head_read.py) verified the same scoresall packets using two weight constructions, direct prefix setup and audited local pages. It compared all seven Akita terminal values in each of [128 runs](../../bench/akita-opening-chain/results/head-factors/head-read.csv) across eight requests. Every value matched on both routes.

For the direct prefix on Apple M3 Pro with four Rayon workers, the [medians](../../bench/akita-opening-chain/results/head-factors/head-medians.csv) at p1001 fell from 66.83 to 22.77 ms for the sum of the four attention timers and from 260 to 215 ms including process startup and the rest of verification. Peak process memory changed from 341.03 to 344.44 MiB. At wiki00, with a single prediction, the same two comparisons were 66.42 to 23.54 ms and 250 to 205 ms. The two shortest examples had no median wall improvement at the available timer resolution.

The reduction comes from evaluating shared time factors before head weights. The proof and public setup files were unchanged. Machine load and the coarseness of the wall timer limit these observations. The audited page path also recomputes an independent reference. Neither timing measures CUDA proving.
