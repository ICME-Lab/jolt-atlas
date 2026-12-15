---
id: O0051
from: [I0198, F1280, F1281, F1288, F1290, F1291, O0028, O0048]
keywords: [CUDA, Hopper, warp, occupancy, register pressure, product tree, short witness, restoration, bandwidth, round batching]
---

# Restoring the output absorbed the gain of the larger grid on an H100

The [three-round comparison](../../bench/akita-opening-chain/research/warp-grid/README.md) starts with prepared 16-bit words and finishes with N/8 elements of the Akita quadratic extension. It includes reductions between thread blocks. On a [single H100 80 GB HBM3](../../bench/akita-opening-chain/results/warp-grid/device.json), eight literal test cases matched, followed by 192 checked CUDA event measurements across six synthetic shapes. The challenges were fixed and the transcript was untimed.

| Method | Grid and third message, ms | Restore, ms | Total, ms | Extra table at depth 28 |
|---|---:|---:|---:|---:|
| Two rounds and store | 11.843 | 2.454 | 14.293 | 1 GiB |
| Two rounds and replay | 11.733 | 3.818 | 15.553 | 0 |
| Three rounds on four lanes | 10.420 | 3.816 | 14.269 | 0 |
| Three rounds on a warp | 10.598 | 3.815 | 14.445 | 0 |

These [sums of medians](../../bench/akita-opening-chain/results/warp-grid/mix.csv) weight the eleven trees of a 1,024-position request. The four-lane result saves an estimated 1.42 ms through the third message, then adds 1.36 ms during restoration. The estimated total difference from storing is below 0.2%. The [individual shapes](../../bench/akita-opening-chain/results/warp-grid/medians.csv) differ in both directions. At depth 28, four lanes beat the stored control in eight of eight blocks. At depth 27 with four shifts the count is zero of eight.

The [occupancy ceiling](../../bench/akita-opening-chain/results/warp-grid/resources.csv) rose from 18.75% to 75% when spreading 31 terms over a warp, with register counts falling from 160 to 40. The corresponding grid total did not fall. Neither the ceiling nor the count of removed bytes determines elapsed time. The differential test allocated all buffers. The table size is a possible saving for a dedicated implementation. The experiment measures neither physical traffic nor a full proof. It suggests testing how to make the next message during restoration.
