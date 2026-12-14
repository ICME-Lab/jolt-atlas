---
id: O0034
from: [I0169, F0922, F0925, F0926, F0927, F0928, F0929, F0930, F0931, F0932, F0933, O0033]
keywords: [packed trees, gap remainder, quotient fold, fraction, Qwen3-0.6B, wire bytes, peak memory]
---

# The packed trees save nearly half a megabyte at 1,024 rows

[The eight full runs](../../bench/akita-opening-chain/results/packed/compare.csv) and [four retained contraction checks](../../bench/akita-opening-chain/results/packed/checked/compare.csv) used the same Qwen3-0.6B Q10 requests as [O0033](O0033-channel-slots.md). In the four repeated cases the 16 public files matched byte for byte. The model, registration, input, commitments and side files stayed unchanged between the two encodings. The [wire check](../../bench/akita-opening-chain/results/packed/sizes.csv) reproduced the predicted 454,176, 593,104 and 498,992 bytes of product savings at heights 64, 256 and 1,024.

In p1001 the QA scalar, QA fraction and state reductions saved 347,584, 64,512 and 86,896 bytes respectively. Other lengths saved 103 bytes. The packet fell from 2,139,298 to 1,640,203 bytes. Reversible transport used 1,404,513 bytes. The 4,108-byte request and 443,016 bytes of reusable material are separate. The cover still costs 7,929,261 packet bytes. Its head and embedding data are unaffected.

[The phase measurements](../../bench/akita-opening-chain/results/packed/phases.csv) show that all five long gap reads fell from 1.87–1.89 s to 0.57–0.60 s with four workers on an M3 Pro. Deriving a gap from its two first round endpoints skips the separate initial expansion of 234,881,024 quotient words and its folds. The logical initial writes total 3,758,096,384 bytes across 28 layers. Only one 134,217,728-byte initial buffer is needed at a time in the comparison. The prover still produces, commits and reads the quotient words for other equations.

All five long packed processes reached their peak before range work. The p1001 prover and verifier took 61.90 and 0.43 s with 5,749,867,072 and 598,280,640 peak bytes. The scalar range and fraction phases still took 8.47 and 4.94 s. The fraction phase was slower than the earlier run in every long case. These single local comparisons do not establish a speed guarantee.

[Fresh reductions](../../bench/akita-opening-chain/results/packed/relations.log) rejected a permutation of gap remainders and an exchange across layers. [The plain verifier](../../bench/akita-opening-chain/results/packed/replay.log) accepted the four restored examples without private weights and rejected 245 [changes](../../bench/akita-opening-chain/results/packed/rejections.csv) including pair swaps that preserve immediate parent values.
