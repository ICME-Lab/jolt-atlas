---
id: O0101
from: [I0254, E02083, E02097]
keywords: [Akita, packed trace, W16, planner, signed digit, layout, layer commitment, communication]
---

# Packing changes the number of active inner digits at the same signed width

The [planner experiment](../../bench/akita-opening-chain/research/packed-trace/README.md) uses the trace planes for the early inputs and high corrections of the 24-request Maverick replay. Each plane has twenty address bits. Pool planes into polynomials with k more bits. Replan for each group and validate the serialized catalog. The [audit](../../bench/akita-opening-chain/results/packed-trace/audit.log) covered all 342 choices. The count planes introduced later are excluded here.

Selected [routed configurations](../../bench/akita-opening-chain/results/packed-trace/catalog.csv) with 24 slots follow. Bytes per recipient charge the longer path, trace evaluations, packed rounds, the commitment and planner-estimated opening payload. They exclude the first 20 trace rounds, the initial path and outer framing.

| Width | k | Polynomials | Whole spare planes | Inner digits | First witness entries | Recipient bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 13 | 3 | 486 | 0 | 4,076,863,488 | 71,992,448 | 93,084 |
| 16 | 2 | 774 | 0 | 6,492,782,592 | 81,782,400 | 96,972 |
| 16 | 3 | 387 | 0 | 12,985,565,184 | 110,153,472 | 90,971 |
| 16 | 4 | 194 | 8 | 3,254,779,904 | 77,244,800 | 88,077 |
| 16 | 5 | 97 | 8 | 3,254,779,904 | 75,056,768 | 86,716 |
| 16 | 7 | 25 | 104 | 3,355,443,200 | 76,205,696 | 85,948 |

For W16 at k = 3 the validated inner basis used four digits. At k = 4 it used one. The latter choice in [O0100](O0100-live-trace.md) uses 1,024-coefficient rings and a 16,777,216-byte signed response buffer. At k = 5 the ring doubles and both types of challenge terms occur. A dedicated dense W16 configuration at k = 3 would have 3,070,230,528 inner digits. The observed hardware timings apply only to the implemented layout. The setup, source, witness and response sizes price distinct resources.
