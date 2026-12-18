---
id: O0414
from: [I0756, I0767, O0393, O0413, E05441, E05442]
keywords: [sampled final queries, odd mass, predecessor, support, correction weight, binary chunks]
---

# The change to the odd label is sparse on the saved final queries

Take the [run103 gaps](../../bench/akita-opening-chain/results/qwen3-4b/run103/rows.tar.xz) at mass 4096, the final query and every eighth layer-head, 144 rows per length. Visit in increasing gap order. The [individual assignment](../../bench/akita-opening-chain/research/qwen3-4b/odd_sites.py) and [grouped allocation](../../bench/akita-opening-chain/research/qwen3-4b/odd_sites.cuh) agree on every sampled row and the three synthetic capacity rows. Count a group once per distinct nonzero label pair and a binary chunk once per set bit of its multiplicity.

| Tokens | Paired sites | Odd sites | Paired chunks | Odd chunks | Positive e | Sites with t > 0 | Sum of deficits h |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 34848 | 34840 | 5888 | 5843 | 34838 | 234 | 127 |
| 4096 | 43294 | 43277 | 6888 | 6819 | 43271 | 242 | 122 |
| 8192 | 54291 | 54280 | 7080 | 7030 | 54263 | 275 | 147 |
| 16384 | 63025 | 63004 | 7188 | 7125 | 62992 | 257 | 127 |

Here h=4096−Σe and t=w−2e. Only 2/6/15/11 rows require any positive t at zero e. The [row details](../../bench/akita-opening-chain/results/qwen3-4b/odd/last.csv) make it possible to distinguish eliminating a site from retaining its e with zero correction. Even at 16384 tokens the odd rule eliminates only 21 sites. The small number of corrections suggests testing a separate representation. This sample cannot establish the distribution over all query positions or an end-to-end speedup.

Reproduce from the repository root with

```sh
src=bench/akita-opening-chain/research/qwen3-4b
data=bench/akita-opening-chain/results/qwen3-4b
clang++ -std=c++17 -O2 -fsanitize=undefined -fno-sanitize-recover=all "$src/odd_sites.cpp" -o /tmp/odd-host
python3 -B "$src/odd_sites.py" qwen3-4b-proof/demo/device.reg "$data" /tmp/odd-host /tmp/last.csv
cmp /tmp/last.csv "$data/odd/last.csv"
```
