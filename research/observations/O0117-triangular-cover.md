---
id: O0117
from: [I0278, O0116, F1885, F1888, F1890, E02278, E02280, E02281, E02282, E02283, E02284, E02285, E02286, E02287]
keywords: [block cover, integer quadratic, optimal center, triangular numbers, dynamic programming, source words, binary padding, Q10]
---

# How close can adaptive dyadic blocks get to halving a padded table?

The [two calculations](../../bench/akita-opening-chain/research/moment-tail/README.md#triangular-bounds) used the same 2240 Q10 head inputs as O0116. Each causal pair starts at one short word. A certified block replaces any aligned dyadic interval of at least four complete keys in one row. Every comparison below uses [the strict triangular criterion](../intents/I0278-moment-tail.md). No measurement includes a new Akita proof.

## Favorable reference

Give each interval the most favorable integer center and waive the costs of its description, the lift and extra projections. One calculation takes the largest passing parent. A second merges adjacent moments in the opposite direction, checks the vertex of the quadratic margin and minimizes over children and parents. The two three-word counts agreed on every head. [The full results](../../bench/akita-opening-chain/results/moment-tail/dp.csv) include both shorter requests.

| Input | Original words | Three per block | Difference from 2²⁷ | Two if c≤23726564, else three |
|---|---:|---:|---:|---:|
| p1024 | 235110400 | 134242409 | +24681 | 129963698 |
| pmax | 235110400 | 133502255 | −715473 | 129492329 |
| wiki23 | 235110400 | 138483044 | +4265316 | 134457024 |

The cutoff in the last column ensures the whole nonnegative slack fits 48 bits. The difference is relevant to a single binary table. The result depends on the cost per block and applies to this partition and class of common quadratic tests. There is no lower bound here on other Akita layouts.

## One priced design

For the [mean-centered tree](../../bench/akita-opening-chain/results/moment-tail/triangles.csv) on p1024, 93032640 pairs qualified in 17105857 blocks. Charging norm and row digits leaves a saving of 40422792 submitted words and 115143314 range occurrences. The full map and public parameters take 116732928 bits, or 14591616 bytes. The compact width-eight thirds variant instead adds 244610 words. The mixed mean tree saves 43615263 words on pmax and 37051700 on wiki23. On p54 it adds 29714 words.

Keep this construction as a conditional bound and avoid a full implementation at these prices. A compact certified representation of the cover or a different terminal reduction would change the decision. The verifier and the prover must still handle moment checks, commitments, public disclosure and raw score work.
