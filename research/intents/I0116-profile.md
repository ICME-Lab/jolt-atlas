---
id: I0116
from: [I0001, I0089, I0098, I0102, I0103, I0104, I0111, I0112, I0114, I0115]
keywords: [prover profiling, digit packing, gate sumcheck, Metal, peak memory, Akita opening]
---

# Which computations are worth eliminating per request?

Compare the effects of [using 3-bit digits](I0114-packed-response.md) and [combining top digits](I0115-paired-limbs.md) on identical hardware, separating registration, witness processing, inference checks and opening. Determine how many early rounds dominate and whether extending low-bit computation justifies extra memory.

We build on [existing low-bit processing](I0104-prior-work.md). [Dao et al.’s analysis](https://cs.nyu.edu/~zd2131/papers/26-speeding-ccs.pdf) treats equality factors and grids jointly, while [Sable](https://arxiv.org/abs/2611.14083) cuts costs while integer witnesses remain small. We examine the time and array space occupied by the targets of these techniques across all layers and response positions.

The measured implementation mixes Metal and CPU work. Host measurements identify bottlenecks. They do not provide CUDA estimates, speed ratios against FlashProve or standalone GPU memory use.

## Reproduction conditions

On an Apple M3 Pro with 4 threads we ran 3 processes per method including weight registration, in the order 7, 6, 6, 7, 7, 6 tables. Each processed Japanese then English with the same registration. We read weights from compressed masks. Metal handled row reduction and root weight and digit responses. The host handled inference sumcheck, Akita recursion and other work. Row splitting and digit expansion both used depth 7. We compared each complete output against reference data without running the standard computation concurrently. All 12 matched.

[Per-request time](../../bench/akita-opening-chain/results/qwen3-fold/phases.csv) includes reading digits from files, packing, commitment, reduction, opening and writing. It excludes token generation, Trace generation, registration and separate-process verification. Japanese ran first and may include initial Metal library and pipeline costs. Median total fixed setup, weight loading and registration time was 2,299 ms for 7 tables and 2,314 ms for 6. Both register the same group of 36 weight tables.

|Post-registration proving, median ms|Japanese 7 tables|Japanese 6 tables|English 7 tables|English 6 tables|
|---|---:|---:|---:|---:|
|Whole request|6,992.9|6,616.8|6,870.1|6,530.9|
|Digit loading and packing|56.5|47.6|56.0|49.2|
|Digit commitment|138.5|119.2|136.7|118.0|
|Inference reduction|6,195.2|5,878.7|6,113.8|5,802.2|
|Of which preparation for aggregation of D including low digits|299.7|222.4|300.4|222.9|
|Of which D messages|2,940.0|2,233.2|2,926.1|2,226.2|
|Of which gate table H messages|2,525.6|2,993.7|2,532.0|2,999.0|
|Akita opening|582.2|564.7|550.6|551.3|

The medians are independent and show only part of the reduction breakdown. The 6-table method was faster in every run, but much of the cost removed with one D table moved to H. Compare the sum of D and H.

|Per-process median|7 tables|6 tables|
|---|---:|---:|
|peak memory footprint|1,584,272,256 B|1,582,600,960 B|
|maximum resident set size|1,779,859,456 B|1,767,931,904 B|

The 6-table peaks ranged from 1,581,372,224 to 1,584,763,776 B, overlapping the 7-table range of 1,583,059,712 to 1,585,058,624 B. Saving 6 MiB in 3-bit tables cannot be counted directly as a reduction in peak memory.

We summed [per-round](../../bench/akita-opening-chain/results/qwen3-fold/rounds.csv) medians across 6 runs covering Japanese and English. With 6 tables the first 10 rounds accounted for 98.93% of D and 99.80% of H. The largest were D round 4 at about 869 ms and H round 1 at about 1,095 ms. This excludes preprocessing to build range histograms and updates at round end. D rounds 1 and 2 include evaluation of the common histogram for H’s octal digits. The estimate does not fully isolate H.

We therefore first examine [separating numerical and range terms for low digits](I0117-low-projection.md) and investigate whether H can exploit small integers before the first interpolation. If only D speeds up, H will likely dominate.
