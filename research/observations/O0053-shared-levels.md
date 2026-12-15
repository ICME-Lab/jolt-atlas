---
id: O0053
from: [I0182, I0186, I0187, I0195, F1087, F1150, F1151, F1163, O0045]
keywords: [Qwen3-0.6B, GKR, product tree, LogUp, proof size, shared upper levels, independent verification]
---

# Two distinct ways to shorten the attention proof

For the same Q10 requests, compare the wide tree, a two-round linear projection and that projection with the upper scalar and fraction levels shared. On this Mac the full program uses Metal for parts of the trace and prover and Rust for the tree reductions. The public verifier has the request and public registration, with no weights. Each of the three cyclic orders regenerated every public file and compared it byte by byte to its own baseline. Times include startup. These small local samples are sensitive to other work on the machine.

| Predictions in 1,024 rows | Method | Packet bytes | Prover median in s | Verifier median in s |
|---:|---|---:|---:|---:|
| 1 | wideall | 686,497 | 57.68 | 0.37 |
| 1 | linearall | 633,009 | 57.61 | 0.37 |
| 1 | cutall | 529,212 | 60.40 | 0.37 |
| 1,001 | wideall | 692,074 | 62.75 | 0.42 |
| 1,001 | linearall | 638,521 | 62.49 | 0.42 |
| 1,001 | cutall | 534,844 | 65.49 | 0.42 |

For 1,001 predictions the [linear projection](../../bench/akita-opening-chain/results/linearall/compare.csv) cuts the attention arithmetic file from [342,752](../../bench/akita-opening-chain/results/wideall/compare.csv) to 289,072 bytes. [Sharing the upper levels](../../bench/akita-opening-chain/results/cutall/compare.csv) takes it to 185,488 bytes. The 103,584-byte difference matches the 59,568 scalar and 44,016 fraction savings. The Akita opening changes by a further 93 bytes. The smaller 64- and 256-row requests keep the original trees. On the 1,001-prediction request the range stage takes 9.02 and 10.14 seconds, and the fraction stage 4.91 and 6.43 seconds. The additional scans matter.

See the [joint rotations](../../bench/akita-opening-chain/results/cut-forest/matched.csv), [separate-opening controls](../../bench/akita-opening-chain/results/linear-planes/matched.csv) and [opening costs](../../bench/akita-opening-chain/results/linear-planes/grouped.csv). With two openings the 1,001-prediction packet changes from 712,805 to 609,377 bytes and median generation from 63.38 to 66.26 seconds. The transcript lengths predict communication. They say little about the cost of regenerating the data on a CUDA device.
