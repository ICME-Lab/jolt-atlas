---
id: O0033
from: [I0168, F0906, F0907, F0909, F0910, F0912, F0913, F0915, F0916, O0031, O0032]
keywords: [high words, sparse channels, grouped opening, Akita, hidden corrections, public residual energy, Qwen3-0.6B, communication]
---

# A signed time vector per occupied channel replaces the two correction lists

The [full requests](../../bench/akita-opening-chain/results/channel-slots/compare.csv) for the [channel table](../intents/I0168-channel-slots.md) all verified on the Q10 Qwen3-0.6B benchmark. [The size check](../../bench/akita-opening-chain/results/channel-slots/sizes.csv) reconstructs each directory bit, all 255 histogram counts and all adjacent differences from the previous public data. It checks unchanged registration, model, request, attention and digit commitments. [The four additional checks](../../bench/akita-opening-chain/results/channel-slots/checked/compare.csv) recomputed retained contractions. Each produced the same 16 public files as its full run.

On p1001 the 4,175,840 bytes of list data become 69,628 directory, histogram and commitment bytes, 11,472 bytes for 717 projected values, 10,032 bytes of product messages and 960 bytes for the high reduction. The variable-length proofs saved another 144 bytes. The packet falls from 6,223,190 to 2,139,298 bytes. Request and reusable files add 4,108 and 443,016 bytes. With the verified shuffle transport the packet takes 1,903,608 bytes compared with 2,276,295 for [the counts comparison](O0032-multiplicities.md) with its own channel codec. On p54-jp the raw saving is only 43,432 bytes. All requests still pay the same 68,352-byte directory.

[The phase measurements](../../bench/akita-opening-chain/results/channel-slots/times.csv) count 104,448 field pairs for the time projection at height 1,024 and zero verifier pairs. The additional signed witness occupies 41,943,040 bytes as i16. The p1001 commitment, range and sumcheck took 74.5, 220.1 and 21.3 ms before charging any share of the joint opening. The corresponding range and sumcheck took 1.21 ms together to verify. Whole processes took 62.98 s and 0.44 s with 5,902,221,824 and 627,919,744 peak bytes on an M3 Pro with four workers. These are single local runs.

[Public replay](../../bench/akita-opening-chain/results/channel-slots/replay.log) passed for four restored examples on a separate build without Metal. [184 modified examples](../../bench/akita-opening-chain/results/channel-slots/rejections.csv) failed. [Two new reductions](../../bench/akita-opening-chain/results/channel-slots/relations.log) rejected an exchange of unequal corrections within one time vector. The directory and its capacity limit remain. The largest observed 1,024-row support is 17,617 of 20,480 slots. All five long cases also disclose 57·8·1,024 = 466,944 bytes of residual energies, even when only one output is requested.
