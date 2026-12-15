---
id: O0052
from: [I0199, O0051, F1299, F1302, F1303, F1305, F1307, F1308]
keywords: [CUDA, Hopper, modular dot product, short witness, sumcheck, product tree, kernel fusion, bandwidth, recomputation]
---

# A second pass on short words competed with keeping the extension table through round four

The [eight-path comparison](../../bench/akita-opening-chain/research/short-rebuild/README.md) covers four weighted product rounds through the same N/16 output table. [On one H100](../../bench/akita-opening-chain/results/short-rebuild/device.json), the first eight cases matched the seven fields from ordinary folds on the host. [The six timed shapes](../../bench/akita-opening-chain/results/short-rebuild/medians.csv) used two cycles of eight balanced orders each, with independent endpoint and restored-table checks. The inputs were deterministic synthetic words and all draws were preassigned.

| Progressive change | Two-round grid, ms | Three-round grid, ms |
|---|---:|---:|
| Separate scan with wide accumulation | 17.579 | 17.548 |
| Split the known weights at bit 32 | 16.261 | 15.362 |
| Consume the produced fields immediately | 15.237 | 14.758 |
| Drop the earlier remaining table and reconstruct | 14.828 | 14.715 |

[These estimates](../../bench/akita-opening-chain/results/short-rebuild/mix.csv) add medians for eleven calls at 1,024 positions. In the three-round case the eight-term split restoration took 1.646 ms against 3.840 ms for two wide dots and an extension interpolation. The final sixteen-term replay took 1.242 ms against 1.246 ms for reading a table and interpolating. The former avoids the write of the N/8 extension table, up to 512 MiB at depth 28. Both final passes read 2N logical bytes. In the two-round case replay drops the N/4 table but still keeps N/8.

The timing difference between the two improved paths was under 1% of the measured region. Both benefited from low-width reconstruction. The test retains reference buffers and cannot measure an actual reduction in peak memory. It omits the transcript, public setup and the rest of the proof. The next comparison needs sequential draws derived from the messages and a separate reader.
