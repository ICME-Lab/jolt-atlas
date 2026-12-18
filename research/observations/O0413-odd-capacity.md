---
id: O0413
from: [I0767, F5703, F5706, F5713, F5714, F5715, O0411, O0412, E05427, E05429]
keywords: [tight capacity, integer attention, odd mass, registered dictionary, adversarial row, binary chunks, gap support]
---

# Each of the three sparse capacities is attained on a row of registered gaps

The [enumerator](../../bench/akita-opening-chain/research/qwen3-4b/odd_capacity.py) reads the [4B registration](../../qwen3-4b-proof/demo/device.reg), checks its digest against O0412 and checks all 131072 entries against the generated 4096-unit table. The [output](../../bench/akita-opening-chain/results/qwen3-4b/odd/capacity.json) retains every synthetic row as triples of gap, selected w and multiplicity. Each row has predecessor total 4097 and each active choice obeys the reduced dictionary. Select positive current entries first and any needed zero-current entries last.

| Objective | Active addresses | Distinct (e,w) | Binary chunks | Current mass |
|---|---:|---:|---:|---:|
| Most labels | 128 | 128 | 128 | 4033 |
| Most chunks | 476 | 92 | 174 | 3859 |
| Most addresses | 4097 | 2 | 2 | 0 |

Thus none of the three capacities can be lowered separately under these assumptions. These are rows of permitted gaps. They need not be simultaneous, nor must the checkpoint attain them. O0411 counts actual (e,f) rather than the new (e,w), so the two sets of run counts have different meanings.

For each low half-price x, the construction takes either (e,f)=(x,x) or (x−1,x), giving w=2x for the even entries. The order by x·2^b yields 173 binary digits of cost 4056. Raising one plateau by 40 spends the remaining mass. The next digit would have cost 46. The final singleton has (e,f,w)=(0,1,1). Grouping identical labels preserves the selected digits. The flat example has 4096 identical even entries and one odd entry.

| Table | Positive jumps | Extra full choices | Extra endpoint and odd choices | Total per orientation |
|---|---:|---:|---:|---:|
| Registered 4096 | 3370 | 8194 | 7467 | 138539 |
| Generated 32768 | 7346 | 65538 | 40115 | 171187 |

The larger table uses the same exponential argument as the long-context experiment. Its example rows attain 362 runs, 504 chunks and 32769 active sites separately. F5713 and F5714 instantiate only the first mass. The registration does not authorize the larger table for the existing proofs.

For a separate check, enumerate every multiset of up to four pairs with 0≤e≤f≤4 and f≤1 on e=0. For each length n, try every budget from zero through 4n+1. Across 30520 tests, all 6160 crossings admitted a witness. Every constructed witness attained the minimum over the full interval choices. No other case admitted a witness.

Reproduce from the repository root with

```sh
python3 -B bench/akita-opening-chain/research/qwen3-4b/odd_capacity.py qwen3-4b-proof/demo/device.reg /tmp/odd.json
cmp /tmp/odd.json bench/akita-opening-chain/results/qwen3-4b/odd/capacity.json
```

This calculation does not price the two address reads, count binding, integer lifting of other relations, proof size or GPU time.
