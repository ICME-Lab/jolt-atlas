---
id: O0407
from: [I0753, I0754, I0755, I0756, I0758, F5625, F5626, F5628, F5630, F5631, F5632, O0395, O0396, O0405, E05355, E05357, E05359, E05360]
keywords: [Qwen3-4B-Instruct-2507, binary chunk, full attention, long context, query multiplicity, transposed runs, memory, communication]
---

# All queries confirm compression in the upper eight causal rectangles

Use the [H100 diagnostic](../../bench/akita-opening-chain/research/qwen3-4b/support.cuh) on the alternating history and space panels of O0395 with the same extended RoPE and two registered or diagnostic mass tables. The 4096-unit rule is the released rule. The 32768-unit rule is a separate integer function. The [log](../../bench/akita-opening-chain/results/qwen3-4b/run117/support.log) matches [run 106](../../bench/akita-opening-chain/results/qwen3-4b/run106/long.log) on each of the 288 first-panel layer hashes, eight sequences of greedy winners and the full and subsampled final-query gap hashes. The diagnostic counts all queries and heads. The active, candidate and fallback counts reproduce [run 106](../../bench/akita-opening-chain/results/qwen3-4b/run106/groups.csv).

Keep the bottom triangles dense. For each of the eight highest differing time bits use the full-square batches of I0755, up to 65536 addresses on each side and 2²⁸ sites per batch. Group each active query's keys in that square by both masses. Count the distinct nonempty runs and the set bits of each run length. The [ledger](../../bench/akita-opening-chain/research/qwen3-4b/query_cost.py) checks that the weighted sum of chunk sizes plus active bottom sites recovers the total active population.

## Logical size before proof and workspace

In each batch the direct encoding charges two 16-bit addresses per record plus one cut per nonzero label class, each digit in one 16-bit word. An endpoint through m needs bit_length(m) digits for a list of length m, taking a zero leading digit as public when necessary. The binary encoding stores one key address per record and one query address per chunk. For k chunks at width t, charge the least of two explicit coefficients per chunk, one current mass per chunk plus a cut per possible positive increment, or one cut per allowed label pair. Restrict the alphabet using F5632. The [batch results](../../bench/akita-opening-chain/results/qwen3-4b/run117/batches.csv) and [totals](../../bench/akita-opening-chain/results/qwen3-4b/run117/cost.csv) use observed counts. Count metadata separately at four bytes per class.

| Units | Positions | Direct GiB | Binary GiB | Address reads vs direct | Binary count bytes |
|---|---:|---:|---:|---:|---:|
| 4096 | 1024 | 0.659 | 0.449 | 65.63% | 1872 |
| 4096 | 4096 | 4.019 | 2.544 | 61.37% | 9792 |
| 4096 | 8192 | 9.944 | 6.074 | 59.46% | 21888 |
| 4096 | 16384 | 23.242 | 13.888 | 58.20% | 56448 |
| 32768 | 1024 | 1.317 | 0.930 | 67.70% | 1872 |
| 32768 | 4096 | 11.143 | 6.957 | 60.47% | 9792 |
| 32768 | 8192 | 32.177 | 19.124 | 57.91% | 21888 |
| 32768 | 16384 | 85.918 | 49.491 | 56.25% | 56448 |

At 8192 positions and 4096 units, all 576 batches favor the binary layout on short words. The 2639324962 strict records occupy 499249771 binary chunks, giving 3138574733 addresses. Using explicit labels throughout would take 4137074275 words. Increment cuts bring this to 3637925158. The per-width choice brings it to 3260946295. These counts exclude the bottom triangles, authenticating the genuine histogram, all other commitments, padding, sorting, proving the reads and temporary arrays. The dense product still sees every covered site.

## Reversing the repeated axis

The [multiplicity ledger](../../bench/akita-opening-chain/research/qwen3-4b/query_spectrum.py) charges each count at the bit length of the batch capacity divided by that multiplicity with integer rounding down. For a hybrid of I0758, coalesce the lowest d bits and keep the remaining powers of two. The number of nonempty residuals is bounded above by the sum of their bit populations and by the run count less the disjoint maximum-length class. Each low population is a lower bound, as is the run count minus all high populations. These [bounds](../../bench/akita-opening-chain/results/qwen3-4b/run117/spectrum.csv) use the observed marginals and are exact at both endpoints.

| Positions at 4096 units | Binary query reads | Upper bound at d=5 | One per run | Packed count bytes in that order |
|---|---:|---:|---:|---:|
| 8192 | 499249771 | 370963477 | 350493528 | 14724 / 54252 / 1321848 |
| 16384 | 1012192669 | 741020756 | 691666305 | 38682 / 132534 / 7646814 |

The hybrid recovers most of the potential query-read reduction at a fraction of the full histogram traffic. The transposed layout also changes the coefficient cuts and public mask evaluation. No complete long proof or end-to-end CUDA speedup follows from these storage or address counts.
