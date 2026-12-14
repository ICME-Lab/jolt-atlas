---
id: O0043
from: [I0184, O0001, O0012, F1103, F1104, F1105, F1106, F1107, F1108, F1109, F1110, F1111, F1112, F1113, F1114, F1115, F1116, F1117, F1118, F1119]
keywords: [Qwen3-0.6B, Q10, signed 24-bit, RMSNorm, RoPE, local counterexample, 33-bit gap, spectral certificate]
---

# Three layer-height combinations need a 33rd bit on the local input domain

Use the public model files for p54, p216 and p1001. Admit arbitrary signed 24-bit inputs to the local Q and K normalization, the registered gains, the integer Q4 phases and both specified roundings. Each bound covers all heads and positions in that layer. An upper bound below 2³² is sufficient even for a difference between the maximum and minimum score of a causal row.

| Height | Layers passing using one uniform energy budget | Passing with pair budgets | Largest bound over all layers | Local obstruction in layers |
|---:|---:|---:|---:|---|
|64|27|28|3,299,060,290|None|
|256|26|27|7,898,793,676|0|
|1,024|21|26|8,560,336,706|0 and 5|

Layer indices start at zero. The last maximum uses the coordinate refinement of [I0184](../intents/I0184-score-bounds.md). At T = 1,024 it reduces the worst pair bound of 8,751,494,039 to below 2³³. No coefficient, clamp or model output changed.

The [three examples](../../bench/akita-opening-chain/results/score-bounds/witness.csv) use one nonzero raw query entry, opposite keys in two causal positions and other keys zero. The raw magnitudes are 16, 16 and 64. Even the normalized and rotated coordinates fit the signed correction representation. The resulting gaps are 4,904,429,772, 5,306,914,072 and 4,444,079,732. [F1119](../Akita/ScoreBounds.lean) checks the integer arithmetic for these extracted constants.

See the [per-layer bounds](../../bench/akita-opening-chain/results/score-bounds/bounds.csv) and [independent check](../../bench/akita-opening-chain/results/score-bounds/check.log). The mathematical inequalities are formalized. The mapping of file bytes to the constants and the certificate computations are checked by programs. No token sequence is known to produce one of these raw examples. [O0001](O0001-attention.md) concerns actual sequences. The result justifies treating the large-gap case as three local exceptions in the tested geometry.
