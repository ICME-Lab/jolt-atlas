---
id: O0395
from: [I0741, O0393, F5538, F5539, F5540, F5541, F5542, E05293, E05294]
keywords: [sparse attention, zero label, grouped keys, position lookup, virtual marks, routing]
---

# Small groups of keys preserve much of the tail on the sampled long rows

[Count](../../bench/akita-opening-chain/research/qwen3-4b/sparse_groups.py) one aligned key block if any of its sites has a nonzero mass or predecessor. At the two masses the first gap with both zero is 17231 or 21206. Use one last query in every eighth head from [O0393](O0393-long-forward.md), 144 rows per length. The table reports the fraction of all keys [retained](../../bench/akita-opening-chain/results/qwen3-4b/sparse/groups.csv) at each grouping width.

| Units | Slots | 1 | 2 | 4 | 8 | 16 |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 1024 | .236 | .324 | .433 | .556 | .672 |
| 4096 | 4096 | .073 | .107 | .155 | .226 | .322 |
| 4096 | 8192 | .046 | .070 | .104 | .157 | .235 |
| 4096 | 16384 | .027 | .042 | .065 | .102 | .159 |
| 32768 | 1024 | .524 | .633 | .738 | .833 | .900 |
| 32768 | 4096 | .195 | .261 | .344 | .450 | .572 |
| 32768 | 8192 | .133 | .184 | .252 | .343 | .458 |
| 32768 | 16384 | .084 | .122 | .174 | .248 | .347 |

A block starting at b with low key weights vᵣ and a shared high factor w contributes w [b Σvᵣ + Σ(r+1)vᵣ] for marks b+r+1. This accounts for a whole block's contribution to the dense mark opening. For a fixed row the attention weights are also affine in the projected V entries. Folding the low key dimensions first makes one value query per retained block sufficient for that part of a terminal.

For a hypothetical routing charge of four weighted sites per retained block the width-four counts at 8192 become .208 and .504. The price of the dense ordinary product, sparse record authentication and tail multiplicities is additional. These ratios cannot be treated as prover savings. The short query cases leave little room even under this simplified charge. Measure the causal prefix and both block orientations before deciding where to use a sparse path.
