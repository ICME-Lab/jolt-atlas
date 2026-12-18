---
id: O0383
from: [I0727, I0729, I0730, F5493, F5494, F5495, F5496, F5497, F5498, F5499, F5500, F5501, F5502, F5503, O0327, O0345, O0381, O0382, E05236, E05240, E05242, E05243]
keywords: [Qwen3-4B-Instruct-2507, H100, private normalization, one-hot band, cubic sumcheck, verifier time, sparse height, communication]
---

# The private band removes 84.49 percent of the long history packet

Use the 36-layer integer Q40 registration from [O0381](O0381-single-root.md). The full example has 1024 input positions and 1001 greedy predictions. It includes the last token and the stop rule. The author starts from the uploaded IDs on one H100 HBM3 with CUDA 13.2. It ends after returning the proof and waiting. The M3 Pro reader uses three workers and the trusted 911660-byte registration. Reader medians use one warmup and four retained rounds per input. The old proof was also read with only the shared-axis algebra changed.

| History | Bytes | GPU ms | Reader ms |
|---|---:|---:|---:|
| [Public directions](../../bench/akita-opening-chain/results/qwen3-4b/run93/reader-phases.csv) | 2641292 | 1486.05 | 434.94 |
| [Same bytes with shared axes](../../bench/akita-opening-chain/results/qwen3-4b/run93/shared/reader-phases.csv) | 2641292 | 1486.05 | 169.35 |
| [Private band and factored trace](../../bench/akita-opening-chain/results/qwen3-4b/run94/reader-phases.csv) | 409796 | 1434.32 | 138.36 |

The three [history replays](../../bench/akita-opening-chain/results/qwen3-4b/run94/packed.log) give 1432.26 to 1436.49 ms and the same bytes. The median gives 697.89 predictions/s. The GPU allocation was 62688067584 bytes. The instrumented [unsplit schedule](../../bench/akita-opening-chain/results/qwen3-4b/run94/detail.log) agrees on packet digests for both long examples. Its private reduction took 13.71 ms per input. Signed state and rotation assembly took 9.29 and 22.22 ms. The whole-author change includes both the new proof and the factored assembly. The previous GPU timings were on another lease.

## What took the place of each public direction?

The old history sent 2242560 fixed direction bytes. In [this construction](../intents/I0730-private-band.md), the list lengths take eight bytes, 65 exceptional records take 1950 bytes and 1987 signed edits take 7948 bytes. There are no jump coordinates on this input. The original prefix product stays at 976 bytes. Only the new cubic reduction adds fields, 84 elements or 1344 bytes. Its 53 limbs per row fit in fourteen existing spare planes and their unsigned range sites. The same early trace commitment binds all values. The rectangular map gives one time and one stage projection to the verifier. Its new work scales with their sum and the sparse lists. These lists can grow on other examples. Private here means omitted from the explicit packet. There is no zero-knowledge claim.

The header takes 55137 bytes including the model-independent framing, trace root, 1001 screen records and 2162 exact candidate scores. The range arguments consume 50176 bytes, lookup 73312, the remaining application 6544 and native openings 224627. The reader takes 0.11 ms on the public data, 0.06 on the prefix and 6.36 on the new rows. It still spends 28.71 ms on moments, 23.87 on matrix reads, 21.64 on native checks, 19.92 on trace, 16.62 on ranges and 16.45 on lookup.

## Limits of the test

[Verification controls](../../bench/akita-opening-chain/results/qwen3-4b/run94/reader.log) include 43 expected rejections in 52 checks. The altered last token produced 1000 matches, the shortened response 11 matches and an invalid boundary. The long public-tape case is a deliberate mismatch with 916 of 1001 matches and 1175916 bytes. The one-target sample passes. The [pair](../../bench/akita-opening-chain/results/qwen3-4b/run94/pair.log) shares the public prefix, passes both checks at 764651 bytes and took 2490.48 ms on history. The [short proof](../../bench/akita-opening-chain/results/qwen3-4b/run94/short.log) still took 1416.24 ms at 358741 bytes since the trace capacity is fixed.

These checks do not establish extraction, a concrete work factor or the absence of implementation errors. A changed packet also changes the transcript. Direct tests of bad early limbs before generating a fresh proof are a separate question.
