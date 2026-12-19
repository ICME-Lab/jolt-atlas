---
id: O0420
from: [I0778, I0803, O0312, O0418, O0419, F6370, F6402, F6403, F6416, F6417, F6418, F6423, F6425, F6426, E05682]
keywords: [Q4Head38, Q4Pair38, work curve, verifier reserve, conditional soundness, accounting, guarded attempts, fixed tape]
---

# Which loss does each 4B ledger count?

The [calculation](../../bench/akita-opening-chain/research/qwen3-4b/soundness/work.py) checks the reader, model registration, native catalog and joint schedule hashes from [O0418](O0418-tape.md) and [O0419](O0419-joint-channel.md). Its [output](../../bench/akita-opening-chain/results/qwen3-4b/soundness/work.json) gives the degree or dimension charges in tape order. The last binding step belongs to the external transcript argument. Its empty list means that the application calculation stops there.

```sh
base=bench/akita-opening-chain
python3 -B "$base/research/qwen3-4b/soundness/work.py" | cmp - "$base/results/qwen3-4b/soundness/work.json"
```

## Covered, chronological ideal experiment

Set q = (2^64 − 59)^2. In an ideal suffix after successful work, the two large terms are 2^31 and 971571199. The two first disputed roots contribute at most 871 and 786. Other terms total 462. Their sum divided by q is about 2^−96.461537244 for one lane. Squaring this particular application term requires the chronology and per-history coverage in F6403. Uncovered outcomes still need their own bound.

The separate count proposal in I0799 adds 15 to this numerator, 47 extension outputs and seven bulk questions. The proposed shape assumes unchanged byte lengths after the lead and the same native plan. The 7716 extension fields, 256-byte histogram root and two 16-byte nonces occupy 123744 bytes after the lead before the native frame length. Only the existing shape was observed.

## Fresh logical attempts

With local attribution, fresh masks and fresh conditional outputs, the two individual guarded ceilings fall to 128 and 232 units of 1/q. Using all nine tree prices adds 6522. The two possible completion totals are 7344 and 7359 before native charges. Of 421 work records in the observed native catalog, 400 have at least two bits. The 439 records represent 2034 entries after multiplicity. The 844 squeezes count each observed work check and every output in the subsequent runs separately. Their cost in permutations differs. The two schedules use at most 15566 logical questions in a final paired check including the application hashes. Setup, reference construction and physical costs remain separate.

Compare the following conditional upper bounds without common failures at original budget W. The first needs the completion and short-history premises of F6416 or F6417. The second needs distinct chronological hits at the specified rate. Neither follows just from the fixed-tape calculation.

| Expression | −log₂ at W = 2^64 | log₂ first W reaching 1/2 | log₂ first W reaching 1 |
| --- | ---: | ---: | ---: |
| 232 W/q + 2^−153 | 56.142019 | 119.142019 | 120.142019 |
| choose(W + 16384, 2) × (232/q)^2 | 113.284038 | 120.142019 | 120.642019 |

Integer crossings use exact fractions before taking logarithms. For all positive W, sufficient comparisons with W/2^120 leave room for common terms bounded by 23 W/q or 150 W/q respectively. At 100 bits these ceilings become 268435223 and 268435455. The negative comparisons at 121 indicate that the sufficient test fails even without common charges. The analysis does not estimate actual success, native extraction, the size of any common error, or a security level for the released verifier.
