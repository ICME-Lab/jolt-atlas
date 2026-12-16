---
id: O0207
from: [I0150, I0286, I0334, I0493, I0494, I0495, F3358, F3359, F3360, F3361, F3362, F3363, F3364, O0205, O0206, E03519, E03522, E03523, E03524]
keywords: [Q10, exact mean, shared mask, adaptive pattern, compatible rows, virtual range, weighted histogram]
---

# A few hundred patterns cover all measured long requests separately

Recompute the full [sparse mean inputs](O0206-sparse-mean.md) for the doubled and half equations in [I0495](../intents/I0495-mean-patterns.md). Each request has its own bank. Sort rows by decreasing count of forced positions and then by input order. Start at the all-zero pattern, try both orientations and merge into the first compatible group. Fill still free bits with zero. Check every mask and one deterministic weighted projection against dense selection.

Across the eight long inputs the half form used 172 to 232 patterns, the doubled form 574 to 816. In p1001, 41494 half rows force both choices somewhere in the row. The number of forced positions is 461996 among 58720256. For the doubled form the corresponding counts are 97243 and 722599. Forced positions differ from I0494 because the center and stride can differ. The [actual bank](../../bench/akita-opening-chain/results/mean-patterns/bank.csv) includes the zero pattern.

| p1001 | Half | Doubled |
|---|---:|---:|
| Patterns | 193 | 669 |
| Public patterns in bytes except zero | 3072 | 10688 |
| One full late vector at 16 bytes per entry | 3088 | 10704 |
| Early signed words | 1835008 | 1376256 |
| Added row ranges | 2293760 | 917504 |
| Weighted occurrences | 458752 | 458752 |
| Ordinary occurrences with the other O0205 roles | 423285294 | 421909038 |

For comparison the [other orders](../../bench/akita-opening-chain/results/mean-patterns/layouts.csv) on p1001 use 255 half patterns in input order, 232 without swapping the two offsets in nonuniform rows and 308 with an initial Walsh bank of 128 entries plus new masks. The [ledger](../../bench/akita-opening-chain/results/mean-patterns/prices.csv) counts one signed word per early scalar for an honest trace. An eight-word encoding with one weighted read per word would require 3670016 such occurrences. See the [replay](../../bench/akita-opening-chain/research/mean-patterns/README.md) for the precise assumptions.

The assignment is greedy and has no optimality guarantee. These payloads precede headers, padding and authentication. The range counts still exclude the other norm and high-part checks and terminal costs from O0205. An Akita proof of this variant has yet to be timed.
