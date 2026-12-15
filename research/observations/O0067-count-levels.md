---
id: O0067
from: [I0214, O0052, O0055]
keywords: [CUDA, product tree, count planes, checkpoint, level retention, histogram, H100]
---

# Direct extraction makes an eight-row checkpoint attractive for counts

For the [six synthetic forests](../../bench/akita-opening-chain/results/device-tags/roots.csv) at the p1001 masses, a 32-bit count per row sufficed to form each product by bit extraction. All four methods returned identical bytes across 32 measured rotations and a warm-up. A host calculation with two products over odd and even rows checked all 1,120 roots. The shift was fixed and nonzero. Half the mass goes to row zero and the remainder alternates between even and odd rows.

On the H100, [the largest forest](../../bench/akita-opening-chain/results/device-tags/forest.csv) had 16 panels and 512 planes. The following times are medians of device event intervals. Storage includes the original counters and levels from the first saved product through the roots.

| Source | Rows per first product | Logical bytes | Time in µs |
| --- | ---: | ---: | ---: |
| Materialized 16-bit leaves | 4 | 339,730,432 | 374.352 |
| Direct bits | 4 | 272,621,568 | 207.120 |
| Materialized 16-bit leaves | 8 | 205,512,704 | 334.640 |
| Direct bits | 8 | 138,403,840 | 191.936 |

For the four residual panels the last method used 34,600,960 bytes and 60.144 µs. The two forests could reuse scratch space if the earlier contents can be discarded. The [driver](../../bench/akita-opening-chain/research/device-tags/driver.py) actually preallocates the largest buffers for all variants. These sizes therefore describe live arrays in the calculation, without claiming a measured allocation peak. Histograms start on the device. Descending the tree, proving the omitted lower levels and committing the signed digits remain separate costs.
