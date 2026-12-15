---
id: O0094
from: [I0246, O0089, O0090, O0092, O0093, F1616, F1617, F1623, E02032, E02037]
keywords: [Akita, normalized denominator, rotary embedding, sumcheck, low word, inclusion path, H100, replay]
---

# A real normalized low terminal reaches one Maverick opening

The [second H100 run](../../bench/akita-opening-chain/results/shift-opening/h100) used the same five GGUF shards, integer calibration, 24 requests of length 1,024, 48 layers and non-embedding registration as [O0089](O0089-maverick-products.md). Each pass reproduced the 24 tokens and the digest of 589,824 expert indices. The first attempt stopped between inference and the first round. The [host check](../../bench/akita-opening-chain/results/shift-opening/host.log) now models that tensor's inference mode.

The first pass computes three conditional fields per client. These are the weighted normalized denominator D, the correction C and the last-position head H. Use the joint down output before shifting. Of the 62,290,263,552 raw outputs, omit the 4,849,152 head values and count 3,019,898,880 routed down contributions inside the joint down output. The resulting 59,265,515,520 shifted sites include 7,247,757,312 Q/K sites. Two raw product planes occupy 100,663,296 bytes. Their public transpose agreed with C−D+H in all 24 slots through 17 quadratic rounds and a fresh replay at the new point.

| Measured scope | Seconds |
|---|---:|
| Original 232,134,674,688 bytes from volume, included in preparation | 39.084 |
| Source preparation with overlap | 42.820 |
| Previous registration checked | 6.988 |
| Low terminal inference | 62.491 |
| Coefficients and sumcheck | 0.341 |
| Regenerated input projections | 64.189 |
| Model opening including response | 28.129 |
| Online from start of first replay through receipt of proof | 155.326 |
| Worker including preparation and controls | 230.110 |

The [reader](../../bench/akita-opening-chain/results/shift-opening/h100/volume.json) delivered 5.939 GB/s, with all five hashes at 39.582 s. Each inference consumed 232,119,595,520 compressed bytes from host memory. The two additional proof passes used 231,537,697,280 bytes each. Maximum recorded device allocations were 43.828 GB and 64.639 GB on the two replays and 66.994 GB in the proof phase. The maximum reserved was 71.158 GB. The cgroup counter reached 245.680 GB of 251.000 GB. These are different counters. The [online interval](../../bench/akita-opening-chain/results/shift-opening/h100/completed.json) includes transitions. The second inference accounts for 41% of it. The corresponding conditional product interval in [O0090](O0090-restart.md) was 97.638 s without the low reduction.

The [independent audit](../../bench/akita-opening-chain/results/shift-opening/h100-verify.log) recovered a common statement from all 24 slots, checked the 1,248 input-read count and rejected 432 changes. The worker checked the reads directly, one model column per polynomial and 52 response positions. The isolated host verified clients 0 and 23 under the external registration and rejected six Akita changes for each. With a 78,826-byte Akita proof the [client format](../../bench/akita-opening-chain/research/shift-opening/README.md) uses 92,222 bytes for slots 0–15 or 90,974 for slots 16–23. Both require 880 trusted bytes derived from the worker for this diagnostic. The 101,200-byte format in O0089 required 848.

The projection and pole start from public diagnostics. Nothing here proves the occurrence tree, counts, nonlinear trace, embedding, selected token or full Fiat–Shamir security. An honest replay alone does not constrain a malicious prover. The measured interval cannot serve as a full comparison with FlashProve.
