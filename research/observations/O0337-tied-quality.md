---
id: O0337
from: [I0406, I0432, I0629, O0138, O0149, O0321, O0335, O0336, E04488, E04489, E04490, E04491, E04492, E04494, E04497, E04499, E04501]
keywords: [Qwen3-4B-Instruct-2507, Qwen3.5-0.8B, tied vocabulary, input embedding, next-token quality, teacher forcing, KL divergence, perplexity]
---

# Output rounding changes many more winners than input rounding alone

Use the [4B checkpoint](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) and [0.8B checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17). Each tokenizer independently encodes the test texts used in [O0336](O0336-decoder-intervention.md). The same start indices need not indicate the same character spans. Six WikiText-2 windows and two GSM8K windows of 1,024 tokens each supply 8,184 recorded next tokens per model. Use the continuous reference of each model for its own comparisons. All transformer blocks use the stored language weights promoted to FP32 on Apple GPU. Keep the recurrent operation continuous throughout.

Round the tied embedding to b fractional bits at the input, at the output or at both uses. Keep the other use continuous in the two separate controls. For the integer output the normalized direction and gained scale each have ten fractional bits, the gain includes the checkpoint offset where applicable, and the exact product is rounded once to Q10. All ties round toward positive infinity. The control with only the direction and gain rounded keeps the original output weights and no last rounding. Use FP64 for the continuous projection, normalization and probability reductions. The [study design](../intents/I0629-tied-quality.md) specifies the equations.

## Paired measurements

| Model | Grid | Input-only changes | Output-only changes | Both changes | Both mean KL | Both target hits | Both perplexity change |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4B | 10 | 7 | 94 | 87 | 0.00047925 | 4,899 | +0.00360% |
| 4B | 11 | 2 | 50 | 48 | 0.00012837 | 4,889 | −0.00216% |
| 4B | 12 | 5 | 18 | 20 | 0.00002664 | 4,889 | +0.00363% |
| 0.8B | 10 | 29 | 86 | 87 | 0.00041887 | 4,344 | +0.23017% |
| 0.8B | 11 | 9 | 36 | 39 | 0.00010302 | 4,342 | +0.06706% |
| 0.8B | 12 | 12 | 21 | 20 | 0.00002536 | 4,341 | +0.04621% |

References have 4,893 hits and perplexity 7.04280 on 4B, 4,344 hits and 10.46489 on 0.8B. Just rounding the direction and gain changes one result on each model. No arm changes any winner at a reference margin of 0.5 or more. The largest changed margin in the matched 4B Q10 arm is 0.17017. In 0.8B Q10 input rounding alone raises perplexity by 0.16110%, compared with 0.06856% at the output. Preserving the reference winner and improving the probability assigned to the recorded target can lead to different choices.

Increasing b from 10 to 11 and from 11 to 12 decreases KL(reference ‖ candidate) on every matched window of both models. Paired 95% percentile intervals from 20,000 resamples of eight whole windows contain zero for both 4B target-loss differences and for 0.8B from 11 to 12. For 0.8B from 10 to 11 the estimated NLL change is −0.001629 nats, with interval [−0.003192, −0.000072]. These intervals describe variation within a small previously used panel. Neither independent draws from a population nor a quality threshold for deployment is assumed.

## Checks and limits

The [4B ranges](../../bench/akita-opening-chain/results/qwen35-transfer/four-ranges.csv) reconstitute all three published shard digests and the tokenizer digest. At 4B the Q10 input discrepancy relative to the reference is 1.4224% before the transformer, 0.1972% after eight layers and 0.3864% after 36. It is 1.3270% then 0.6629% after 24 layers at 0.8B. [4B states](../../bench/akita-opening-chain/results/qwen35-transfer/inputs4-trace.csv) and [0.8B states](../../bench/akita-opening-chain/results/qwen35-transfer/inputs08-trace.csv) include the input hashes and squared errors. Separately evaluated prefixes of length 128 agree to relative error below 3.54e−6. A [direct integer and stable softmax check](../../bench/akita-opening-chain/results/qwen35-transfer/tie-check.csv) of one position in each history matched all 176 winners and the sampled NLL and KL within 4.23e−15.

See [4B measurements](../../bench/akita-opening-chain/results/qwen35-transfer/tie4-metrics.csv), [paired 4B differences](../../bench/akita-opening-chain/results/qwen35-transfer/tie4-delta.csv), [0.8B measurements](../../bench/akita-opening-chain/results/qwen35-transfer/tie08-metrics.csv) and [paired 0.8B differences](../../bench/akita-opening-chain/results/qwen35-transfer/tie08-delta.csv). This intervention does not test quantization of the intervening layers, generation, reasoning accuracy, proof acceptance or proving time.
