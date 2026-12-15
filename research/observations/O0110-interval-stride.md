---
id: O0110
from: [I0268, F1750, F1751, F1753, E02181]
keywords: [finite coverage, denominator, signed digit, Diophantine approximation, coprime stride, exhaustive search]
---

# Every denominator from 127 through 2²² has a one-digit encoding

[The host search](../../bench/akita-opening-chain/research/interval-stride/cover.cpp) enumerated lengths L=B+Cq with 1≤C≤B, gcd(C,t)=1, 1≤t≤64, u in {0,B mod t}, q=⌊(B−1−u)/t⌋ and positive integer S under each specified cap on St. These two offsets enumerate every possible q for fixed B,t. For each (L,S) it suffices to try ⌊L/S⌋ and ⌈L/S⌉. The program reconstructed and checked an endpoint certificate for each marked width. The counts below include all integer denominators in the stated range, even those unreachable by a model.

| B | Cap | Missing in 127…130048 | Missing in 4096…4194304 | Missing in 127…4194304 |
|---|---|---|---|---|
| [32768](../../bench/akita-opening-chain/results/interval-stride/32768-1024.csv) | 1024 | 0 | 172 | 172 |
| [65536](../../bench/akita-opening-chain/results/interval-stride/65536-1024.csv) | 1024 | 143 | 135 | 143 |
| [65536](../../bench/akita-opening-chain/results/interval-stride/65536-2048.csv) | 2048 | 0 | 0 | 0 |

The last run covered all 4194178 widths by t=41. The t=1 pass alone missed 33634 widths at that cap. [65535](../../bench/akita-opening-chain/results/interval-stride/65535-2048.csv), [65280](../../bench/akita-opening-chain/results/interval-stride/65280-2048.csv) and [64000](../../bench/akita-opening-chain/results/interval-stride/64000-2048.csv) also covered this range. These are integer search results with a general conditional proof. They do not establish optimal table size, the cost of proving the new row identities, or a result for wider denominators.

From the directory of the source file run the following with assertions enabled.

```sh
clang++ -std=c++17 -O3 -Wall -Wextra -Werror cover.cpp -o /tmp/interval-cover
for item in 65536-1024 65536-2048 65535-2048 65280-2048 64000-2048 32768-1024
do
  /tmp/interval-cover "${item%-*}" "${item#*-}" 64 > "$item.csv" 2> "$item.log"
done
```
