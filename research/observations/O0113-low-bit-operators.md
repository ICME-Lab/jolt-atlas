---
id: O0113
from: [I0265, I0266, I0261, I0262, O0111, F1733, F1734, F1776, F1777, F1778, F1779, E02196, E02197, E02199, E02202, E02203]
keywords: [low-bit quantization, subring, Maverick, signed widths, gate outliers, clipped queries, CRT, Akita]
---

# Almost all gate and clipping branches were inactive on this batch

[The probes](../../bench/akita-opening-chain/research/low-bit-operators/README.md) captured the signed, gain-applied model weights other than the embedding and 282 trace planes per client during the 24-slot, 48-layer [causal replay](O0111-causal-maverick.md). Recorded device intervals totalled 1.432 s for weights and 1.073 s for trace probes. The statistics are diagnostic and the verifier does not rely on them.

## Where a different equation may be worthwhile

The [three nonempty groups](../../bench/akita-opening-chain/results/low-bit-operators/rare.csv) use zero-based layer and group numbers. For the [merged SiLU table](../intents/I0262-clamp-starts.md) exactly 3 of 19,327,352,832 gate slopes were nonzero. They occurred on layer 41, group 12. Each had absolute value one. The 16 planes of T at each layer also contained just three nonzeros. The encoder sets T=0 inside [−16640,16640). The statistics do not provide the three addresses.

Six Q/K pairs had no extended width flags. V had two flags, one each on layers 13 and 44. A true clip at −2048 would not require that flag. To check for this case as well, let c be the clip of start A and d=|A|−|c|. Then A²−c²=d²+4094d. If D=Σd, equality Σ(A²−c²)=D²+4094D implies at most one nonzero d because every cross term is nonnegative. Every layer and group passed this test. The only nonzero pairs (D,Σ(A²−c²)) were (5,20495) and (73,304191). The one nonzero width flag accounts for the whole difference each time. The corresponding V remainder was 1 in both groups. Both true quotients are therefore outside [−2047,2047]. Only 2 of 8,455,716,864 Q/K/V quotients were clipped. Any replacement must still enforce the relation for an omitted exception.

## Width and work

The [widths](../../bench/akita-opening-chain/results/low-bit-operators/widths.csv) are average bits per coefficient under the stated common width. The last two columns give fractions meeting the 11-bit condition in F1778.

| Source | Coefficients | Per word | Adjacent 128 | Ring | Stride 8 | Eligible rings | Eligible orbits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Weights | 399,676,866,560 | 7.449 | 9.985 | 10.202 | 9.986 | 92.92% | 98.03% |
| Trace | 340,644,593,664 | 5.871 | 7.861 | 8.651 | 8.056 | 63.84% | 70.16% |
| Stored exponentials | 24,159,191,040 | 2.320 | 7.970 | 14.000 | 9.854 | 0% | 67.68% |
| High slack bytes | 12,079,595,520 | 0.311 | 0.625 | 1.668 | 1.592 | 100% | 100% |

A 14-bit ring may contain mostly tiny exponentials. A whole-ring fast path misses every ring of that family. The 31-shift estimate only applies to the partial sum within one block. Independent orbits have to be grouped compatibly before packing. These figures omit width metadata and decoding and compare to expanded signed values. They are not a comparison to the compressed model file.

[Among 40,608 actual blocks](../../bench/akita-opening-chain/results/low-bit-operators/blocks.csv), 2,002 were zero, 13,281 other blocks passed the two-limb threshold and all passed the older three-limb source test. Counting two matrix rows, zero skips and the shorter split would change 243,648 limb products to 205,074 per prime. This leaves the forward transform of every nonempty block. The original image transformation interval was 6.311 s in 649.008 s online. That ceiling makes the algebraic removal of entire trace planes a higher priority here. The incidence of rare branches, eligibility and timings do not generalize by themselves.
