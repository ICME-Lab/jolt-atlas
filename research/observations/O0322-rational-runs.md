---
id: O0322
from: [I0220, I0294, I0295, I0616, O0320, F4184, F4185, F4186, F4187, F4188, F4189, F4190, F4191, E04393, E04394, E04396, E04400, E04401]
keywords: [public lookup, division free, reciprocal column, verifier, transposed multipoint evaluation, Qwen3-0.6B, Cauchy matrix, finite differences]
---

# Checking a public weighted table after the last draw

The [new check](../../qwen3-proof/src/dictionary.rs) uses the final point of the same 18-variable reduction to check 25 returned components directly. Each of the two regularly spaced key families admits a cubic numerator and a quartic denominator over a constant offset. [F4185–F4191](../Akita/RationalRuns.lean) allow a projective sum, including irregular tail terms, and two prefix reads for the weight of a constant label run. Every component is checked by cross multiplication with an explicit nonzero test. All-zero weights still require nonzero denominators at live keys. The padded suffix contributes no keys and must have zero evaluation where an entire block is absent.

The original reader allocated 25 × 262,144 extension elements for the public column, or 100 MiB. The new reader adds one 262,145-entry prefix to the common equality weights, about 4 MiB. These are array sizes. Peak memory includes other allocations. The CPU author still needs the materialized column to send the reduction. The change only affects the verifier.

## Identical bytes

[Opposite-order timings](../../bench/akita-opening-chain/results/qwen3-row-cost/run72/terminal-medians.csv) are on an M3 Pro with three workers and the same profile conditions and long history as [O0320](O0320-final-read.md). Both columns already reuse the causal sums. The timer excludes loading the registration. Each vector keeps eight warm reads and the other cases four. No compression or proof generation is timed.

| Protocol | Packet bytes | Previous ms | Projective ms | Previous lookup ms | New lookup ms |
|---|---:|---:|---:|---:|---:|
| Original vector | 19,481,675 | 497.37 | 429.99 | 159.71 | 92.82 |
| Factored vector | 11,452,308 | 441.11 | 375.09 | 145.09 | 79.38 |
| Final vector | 9,414,522 | 301.31 | 232.63 | 146.92 | 78.57 |
| Original single | 19,481,979 | 497.28 | 432.84 | 159.49 | 93.61 |
| Final single | 9,414,403 | 301.27 | 234.72 | 148.16 | 79.59 |
| Original pair | 20,095,966 | 997.69 | 859.58 | 320.63 | 185.39 |
| Final pair | 10,027,660 | 601.53 | 463.99 | 293.59 | 155.79 |

Verification of the previous corpus reproduced all 60 decisions including 41 expected refusals, native offsets, frame hashes and packet digests. Only the verifier change is in the standalone source. The final protocol is an experimental version with the explicit signed-input premise discussed in [E04398](../events.md). These checks confer no additional extraction guarantee. See [the reproduction steps](../../bench/akita-opening-chain/research/qwen3-row-cost/README.md).

## How much could a sublinear method save?

The [rectangular control](../../bench/akita-opening-chain/research/qwen3-row-cost/terminal.cpp) adapts the [earlier transposed calculation](../intents/I0295-dual-evaluation.md) to the actual dense core of 2²² keys, split at 11 low coordinates. The high mask repeats every 128 groups with offset 64 due to the preceding gap region. Return all 17 affected blocks in order. Evaluate at both poles, mix by F4184 and compare with the streaming cross product. This control excludes gap entries, tails, mixed labels and other lookup work. A zero-weight pole is still rejected.

In the [32 synthetic comparisons](../../bench/akita-opening-chain/results/qwen3-row-cost/run72/terminal-core.csv) both methods agree on all 17 components in every regular case and reject the same live poles. At cutoff one the earlier method takes 6,669,544 online base multiplications, 34,284,259 additions and two inversions. Its reusable setup has 38,912 base words, 543,734 products and one inversion. The direct scan uses 34,341,541 products, 77,597,098 additions and zero inversions with the same counted primitives. The full reader timings above use the direct scan. The arithmetic count alone leaves the wall-time ranking open.
