---
id: O0021
from: [I0157, F0765, F0767, F0771, F0772, O0012, O0015, O0020]
keywords: [outlier channels, high limb, sparse dictionary coding, strict majority, Zstandard, grouped projection]
---

# Grouping high words by channel and value accounts for most of the transfer saving

Using the [eight grouped packets](O0020-paired-trees.md), the [offline codec](../../bench/akita-opening-chain/research/causal/channels.rs) grouped the original signed upper words first by channel, then by value. Each group used its shorter representation among a list of 16-bit positions and a bitset. The second variant allowed a strict majority default. The baseline uses four bytes per correction. The range histograms, normalization labels, selected keys, commitments and cover rows passed through unchanged.

The following [whole-packet totals](../../bench/akita-opening-chain/results/channels/transport.csv) count the same ten files. For the shuffled totals, hints, state and qa pass separately through the [existing byte shuffle and Zstd settings](O0015-interval-transport.md). The other seven count at full length.

| Case | Original bytes | Grouped by value | Also use majority | Original shuffled | Grouped shuffled | Majority shuffled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| p54 | 2,275,178 | 2,125,312 | 2,125,312 | 1,375,062 | 1,345,063 | 1,344,469 |
| p54-jp | 2,137,960 | 2,086,935 | 2,086,935 | 1,239,729 | 1,231,937 | 1,231,937 |
| wiki00 | 11,132,001 | 7,341,236 | 7,314,702 | 5,906,232 | 4,824,509 | 4,801,056 |
| p1001 | 10,727,962 | 7,209,535 | 7,183,474 | 5,645,752 | 4,671,275 | 4,654,675 |

For p1001 the 708 nonzero defaults reduced exceptional row visits from 1,040,486 to 643,278, including 144,395 explicit zeros. Only 16,600 of the 991,077 compressed bytes saved required the majority rule. For p54-jp, 38 padding rows out of 64 leave no nonzero majority. This data-dependent rule could save little on other requests. A large number of singleton classes can make the headers costly.

[Per-stream results](../../bench/akita-opening-chain/results/channels/planes.csv) include two fixed extension-field probes on each of 114 residual and 3,360 attention planes, the second with half the time weights zeroed. Both grouped evaluations matched the original sparse reads. For a single complete p1001 projection, a count of multiplications in the expressions changes from 2,080,972 to 28,661 using zero defaults or 29,318 using majority defaults. This counts one term per active channel, class and nonzero default, with masses precomputed. It excludes sums of time coefficients, index decoding and linear work elsewhere. Scalar products involving a base element need not cost a full extension multiplication.

In one local diagnostic the two p1001 streams together took about 22 ms to encode and 14 ms to restore in majority mode, excluding file I/O and the generic codec. Direct and grouped projection probes took about 18 and 5 ms for both points combined. Construction and restoration can therefore consume the arithmetic saving. All 32 side-file round trips matched the original bytes and digests. The ordinary verifier still consumes those bytes and still executes its original reads. These are transfer and isolated field-probe results. The values remain public, and no faster verifier follows from the operation counts.
