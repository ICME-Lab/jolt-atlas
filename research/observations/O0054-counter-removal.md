---
id: O0054
from: [I0180, I0181, I0183, I0185, F1054, F1055, F1069, F1102, F1136]
keywords: [Qwen3-0.6B, paired slacks, LogUp, counter removal, chunked residues, overflow, negative controls]
---

# Removing counters changed the proof less than the logical traffic estimate suggests

The [cyclic replay](../../bench/akita-opening-chain/results/chunked-residues/matched.csv) uses the same Q10 executable on the local Mac with Metal and CPU portions. Each format reproduced all 14 of its own public files in all three orders. On the 1,001-prediction request with 1,024 positions the [medians](../../bench/akita-opening-chain/results/chunked-residues/medians.csv) were as follows.

| Method | Packet bytes | Trace in s | Whole prover range in s | Verifier in s |
|---|---:|---:|---:|---:|
| Original weighted bins | 712,805 | 7.845 | 63.25–66.88 | 0.41 |
| Paired slacks | 712,677 | 7.443 | 63.56–64.79 | 0.41 |
| Paired slacks in chunks | 712,917 | 7.536 | 63.60–68.46 | 0.41 |

Pairing the slacks removes the unweighted quotient-counter plane updates but leaves the weighted bins and the range scans. The [paired](../../bench/akita-opening-chain/results/paired/compare.csv) and [chunked](../../bench/akita-opening-chain/results/chunked/compare.csv) arithmetic files differ by 96 bytes on this prefix. The counter update traffic estimated in I0180 includes cache hits. The total times overlap and local memory pressure varied during these short rotations. Larger heights in [the extension table](../../bench/akita-opening-chain/results/chunked-residues/scaling.csv) are projections of one check.

[Separate marked examples](../../bench/akita-opening-chain/results/saturated-gaps/exceptions.csv) encode zeros with an extra gap digit, and optionally an extra slack digit. All four valid alternatives verified. Four false replacements failed at the high terminal equation during proving. The [archived replays](../../bench/akita-opening-chain/results/saturated-gaps/restored.csv) check the two readers on these restored examples and public mutations. This test does not establish that arbitrary inputs fit the slot capacity.
