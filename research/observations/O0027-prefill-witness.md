---
id: O0027
from: [I0163, F0821, F0822, F0823, F0824, F0825, F0826, F0827, F0828, O0014, O0025, O0026]
keywords: [prefill, causal mask, shared witness, Qwen3-0.6B, score products, exact attention, Metal, peak memory]
---

# Recording the attention witness during the trace shortens the combined pass on long requests

Following [FlashProve's forward pass](../intents/I0163-prefill-witness.md), the Metal tracer returned the selected positions, score gaps and slacks while computing its existing rounded outputs. At 1,024 rows with 28 layers and 16 heads, the host replay had revisited 235,110,400 scores of width 128. The direct path removes 30,094,131,200 scalar score products. It also retires a second value sum. The latter skips zero weights and need not cost the same number of products. The public verifier was already independent of both passes.

The [eight pairs](../../bench/akita-opening-chain/results/prefill-witness/forward.csv) used a local M3 Pro with four Rayon workers, full retained projections, exact Q10 arithmetic and Metal on part of the workload. Times count fresh processes with the known tokens. They include tracing, the host work and all proof files. Greedy token generation before tracing is excluded. [All 16 files per case](../../bench/akita-opening-chain/results/prefill-witness/paired.csv) matched the [three-round control](O0026-energy-window.md) byte for byte.

| Case | Trace before / after s | Binding before / after s | Whole before / after s | Peak before / after GB |
| --- | ---: | ---: | ---: | ---: |
| p54 | 0.786 / 0.854 | 1.032 / 0.913 | 9.35 / 10.02 | 2.119 / 2.116 |
| p216 | 1.413 / 1.727 | 2.077 / 1.452 | 16.79 / 16.53 | 2.867 / 2.963 |
| wiki00 | 5.020 / 6.770 | 11.213 / 5.742 | 60.21 / 56.73 | 5.884 / 4.953 |
| p1001 | 5.910 / 7.605 | 11.153 / 5.748 | 65.19 / 61.83 | 6.567 / 5.742 |

Across the five long pairs, median trace time increased by 1.747 s, while the median reduction in the sum of trace and binding was 3.761 s. Median whole-process savings were 3.39 s, ranging from 3.04 to 3.53 s. A single p54 process instead took 0.67 s longer. Local one-run differences do not separate initialization, allocator and scheduling costs.

At full height, each layer returned 42,008,576 extra bytes through the device bridge before the host split the words. On p1001, 236,991,768 bytes of private QKV encoding disappeared. The median increase in live bytes just after tracing was 837,734,528. The median decrease in the whole-process peak was 1,012,284,736. [The observed peaks](../../bench/akita-opening-chain/results/prefill-witness/compare.csv) depend on when the buffers are filled and freed. The peak difference cannot be inferred from the logical QKV payload alone.

The ordinary packet for 1,001 predictions stays at 10,727,962 bytes. Of those, the attention side file occupies 7,301,700 and its opening proof takes 75,171. The 24 normalization labels per layer and position alone require at least 2,064,384 bytes. Moving this work earlier cannot shorten their encoding.
