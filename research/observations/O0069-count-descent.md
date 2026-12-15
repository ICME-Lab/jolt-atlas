---
id: O0069
from: [I0200, I0201, I0214, I0216, I0217, F1474, F1482, O0067]
keywords: [CUDA, H100, count forest, two independent shifts, product descent, terminal siblings, checkpoint, graph replay]
---

# The sixteen-panel count proof took 6.05 ms at one point and 8.18 ms at two

The [independent Rust reader](../../bench/akita-opening-chain/research/count-descent/README.md) accepted every device proof across fourteen examples, rejected every extra or missing byte at the end and reproduced the terminal siblings directly from the original short words. The [comparison](../../bench/akita-opening-chain/results/count-descent/verified.csv) covered 3,456 root entries, 3,289 quadratic rounds and 167,232 bytes including receipts. The two zero-shift cases are arithmetic controls. The other twelve have full-size synthetic histograms with p1001 panel masses and fixed, distinct shifts across the four attention blocks. No inference transcript or private witness was transferred.

On [one H100 80 GB HBM3](../../bench/akita-opening-chain/results/count-descent/device.json), each median uses twelve post-warm-up CUDA events from interleaved variants. The [largest job](../../bench/akita-opening-chain/results/count-descent/cost.csv) has 2²⁵ leaf words before repetition. Direct4 used 561 graph nodes at one point and 592 at two. Median times including launch, synchronization and a 32 KiB return were 6.092 and 8.216 ms. Graph setup added 3.346 and 3.693 ms once. The proofs used 16,656 and 25,328 bytes. The second adds 512 roots and thirty quadratic coefficients. At four panels the corresponding device medians were 3.434 and 4.113 ms for the attention count forest.

With two points on sixteen panels, Direct8 reduced the logical sum of main arrays from 943,702,016 to 675,266,560 bytes at 9.156 ms. Both used 402,653,184 bytes of pair scratch. [Direct4 ran faster](../../bench/akita-opening-chain/results/count-descent/paired.csv) than materializing the short words in 163 of 168 comparisons. Direct8 was slower in all 168. The fixed buffer pool, auxiliary state, CUDA graph objects, retained tree and working sets of the full prover require separate memory accounting. These observations cover the count forest only. Authenticating the counts, coupling the keys, sampling the independent comparison challenges and proving Q10 are outside the interval.
