---
id: O0134
from: [I0406, O0132, E02780, E02811, E02812, E02813]
keywords: [Qwen4-35B-A3B, Qwen3.5-9B, BF16, paired bootstrap, FP8, task accuracy, truncation, state precision]
---

# A paired quality check gives different answers by task and state precision

## Qwen4-35B-A3B

The [FP8 release](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/main/README.md#L229) identifies the converted weights. For a paired comparison use the [Spheron study](https://www.spheron.network/research/qwen4-35b-a3b-quantization-mtp/) and its [graded rollout metadata](https://www.spheron.network/research-data/2026-12-12-qwen4-35b-a3b-quantization-mtp/rollouts.csv). It specifies SGLang, base revision c93e56b88723 and FP8 revision 96ea0a8503ca. It used high thinking effort, temperature 1, top-p 0.95, top-k 20 and presence penalty zero. The publisher is an infrastructure provider. This is a third-party evaluation.

I independently aggregated 1376 samples from the two arms and calculated the full empirical paired problem-bootstrap distribution of the difference in accuracy. No new generations or grading were run. See [the replay](../../bench/akita-opening-chain/research/bf16-quality/README.md), [paired changes](../../bench/akita-opening-chain/results/bf16-quality/paired.csv), [cross counts](../../bench/akita-opening-chain/results/bf16-quality/counts.csv) and [arm totals](../../bench/akita-opening-chain/results/bf16-quality/arms.csv).

| Test | Problems × samples | Output cap | BF16 correct | FP8 correct | FP8 − BF16 in percentage points with 95% percentile interval |
|---|---:|---:|---:|---:|---:|
| AIME 2024 and 2025 | 60 × 2 | 32768 | 107/120 | 106/120 | −0.83 [−5.83, 4.17] |
| LiveCodeBench v6 | 175 × 1 | 24576 | 106/175 | 101/175 | −2.86 [−8.57, 2.86] |
| MMLU-Pro Hard-393 | 393 × 1 | 16384 | 164/393 | 170/393 | +1.53 [−2.04, 5.09] |

The accuracy endpoints match the reported resampling intervals to two decimals. Only the third lower endpoint clears the study's −5 percentage point margin. All intervals include zero. At a one-point margin none would clear it. For AIME, counting problems with any success among two samples changes the direction, from 55/60 to 56/60. In coding, 16 problems succeeded only under BF16 and 11 only under FP8. On the hard multiple-choice subset those counts were 24 and 30. Random decoding can contribute to both directions. Equal prompt token counts for matched IDs do not verify identical prompt bytes.

The coding totals move from 1937805 to 1889314 output tokens and from 18281 to 18706 output tokens per correct sample. Truncations move from 53 to 55. Generated token counts are a workload proxy. They do not measure proof cost. Resampling captures uncertainty across these problems with their recorded samples. It cannot estimate all seed, engine, grading or benchmark-selection effects. The longest recorded input in these two arms has 1688 tokens. This gives little information about long prefills. The estimates do not transfer directly to a different integer algorithm.

## Qwen3.5-9B

- [Lost in Rounding, Table 4](https://arxiv.org/html/2611.12127v1) changes recurrent storage. On 175 LiveCodeBench v6 problems with two samples each and a 32K cap, FP32, BF16 round-to-nearest and BF16 stochastic rounding respectively give 169, 233 and 179 capped generations. Exploratory pass@1 is 46.3%, 32.9% and 45.4%. The reported BF16 nearest to FP32 length ratio is 1.09 [1.05, 1.13]. Stochastic rounding in a proof would need a fixed, enforceable source of randomness.
- [QUASAR, Table 10](https://quasar-qat.github.io/) reports the percentage reaching 32768 tokens on LiveCodeBench v6 as 54.6 for its BF16 control and 78.1, 82.8, 59.2 and 52.9 for four NVFP4 methods including training. The quantity is non-termination. The controls and interventions differ across papers.
- The [store-only study](https://arxiv.org/html/2611.38968v1) in [I0396](../intents/I0396-delta-rounding.md) assigns different sensitivities to KV and recurrent state under teacher forcing. The long generation evidence gives a separate reason to retain a high-precision state control.

Preserving the original inference policy requires tracking more than the weight format. None of the figures measures either the new integer recurrence or proof time.
