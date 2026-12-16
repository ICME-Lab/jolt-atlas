---
id: O0168
from: [I0432, I0434, I0438, O0161, O0164, O0166, E03065, E03067, E03068, E03072, E03083, E03084]
keywords: [exact length, causal attention, aligned strip, paired heads, padding, proof time, Qwen3-0.6B, public verifier, Akita]
---

# The same full-history attention claim takes less time between powers of two

On [g26](O0154-grid-transfer.md) keep the complete attention function and the real rows. Vary the occurrence tree only. The 25th, 50th, 75th and 95th percentiles of the 256 pilot lengths use the nearest index to 255p and give T=273,345,427,609. Add 512 as a control. Use causal prefixes of the [1024-position WikiText fixture](O0166-sink-proof.md) at these lengths. They match the length conditions of generated answers. Their activations are from the same text, independent of arithmetic answers and their scores.

The [paired strips](../../bench/akita-opening-chain/research/strip-proof/README.md) pay for at most 1% extra leaves in the slack policy. The exact treatment has no extra leaves. The padding control includes a final diagonal block like [O0164](O0164-exact-strips.md). Each treatment uses identical scores, rounded outputs, public input and disclosed side bytes at a given length. The layout is bound in the transcript. Use the same local Apple M3 Pro CPU and four Rayon threads. There are three rotations of three treatments at 345 and four alternating pairs per other length.

| T | Layout | Padded slots | Selected slots | Padded s | Selected s | Median paired ratio | Range |
|---:|---|---:|---:|---:|---:|---:|---:|
| 273 | Slack | 58851328 | 16777216 | 2.484 | 1.076 | 2.306 | 2.304–2.314 |
| 345 | Exact | 58851328 | 26738880 | 2.786 | 1.544 | 1.808 | 1.711–1.820 |
| 345 | Slack | 58851328 | 26738944 | 2.786 | 1.631 | 1.701 | 1.687–1.816 |
| 427 | Slack | 58851328 | 40960000 | 2.779 | 2.198 | 1.267 | 1.259–1.339 |
| 512 | Slack | 58851328 | 58851328 | 3.036 | 3.043 | 1.000 | 0.993–1.003 |
| 609 | Slack | 235143168 | 83886080 | 9.131 | 4.085 | 2.259 | 2.088–2.363 |

Times are medians for warm production. At T=345 the [tree alone](../../bench/akita-opening-chain/results/strip-proof/prove.csv) drops from 2.144 to 0.932 s with exact strips, while warm [verification](../../bench/akita-opening-chain/results/strip-proof/verify.csv) rises from 0.339 to 0.344 s. At T=609 the framed packet falls from 1019985 to 406596 bytes but 448·518·609 bytes of advice remain in either case. Some selected layouts increase peak RSS. At 345 the median process peaks are 762 MB padded, 783 MB exact and 794 MB with slack. The slot and communication optima need not minimize time or memory on a shared machine.

All 41 independent checks succeeded. All five [changed-layout attempts](../../bench/akita-opening-chain/results/strip-proof/tamper.csv) were rejected. The timing gain requires no change to the verified inference procedure or its answer accuracy. It applies to this attention statement with disclosed advice and public arrays. Do not transfer the ratios to a proof of hidden states, a mean across generated answers or the entire model.
