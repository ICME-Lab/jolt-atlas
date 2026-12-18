---
id: O0350
from: [I0001, I0629, I0644, I0645, O0315, O0337, O0348, O0349, E04623, E04624, E04626, E04627, E04630, E04631]
keywords: [Qwen3-4B-Instruct-2507, Qwen3.5-0.8B, full vocabulary, teacher forcing, single pair, SwiGLU, mixed precision, Q40, residual]
---

# One FFN pair keeps a close fit on 4B and reduces KL on 0.8B

Run all layers on the [previous inputs](O0337-tied-quality.md). Both interventions quantize the two uses of the tied embedding at Q12. At each layer recompute the checkpoint attention or recurrence on that arm's own prefix, in FP32. Add its increment at Q34. Feed the exact first passing k=256 direction to the FFN. Keep the same Q18 Gate product. Use the [two-face Q34 or full Q40 rule](../intents/I0645-ffn-transfer.md) in all 36 or 24 layers. Use k=1024 at the output and evaluate every vocabulary entry for every supplied next token. The reference controls reproduce all 16 archived final state arrays byte for byte. Tied denotes the isolated Q12 endpoint experiment with floating intervening blocks.

## Paired quality

Each model has six WikiText-2 and two GSM8K windows with 1023 next tokens each. Use KL(reference ‖ candidate) in nats, changes in the first choice relative to the reference, changes above a reference logit margin of at least 0.5 and first choices equal to the recorded target. Perplexity uses the recorded target throughout.

| Model | Arm | Mean KL | First changes | Large margin | Target hits | Perplexity |
|---|---|---:|---:|---:|---:|---:|
| 4B | Reference | 0 | 0 | 0 | 4893 | 7.04280 |
| 4B | Tied | 0.00002664 | 20 | 0 | 4889 | 7.04305 |
| 4B | Mixed | 0.00237424 | 120 | 1 | 4895 | 7.02933 |
| 4B | Single | 0.00235138 | 123 | 1 | 4896 | 7.02577 |
| 0.8B | Reference | 0 | 0 | 0 | 4344 | 10.46489 |
| 0.8B | Tied | 0.00002536 | 20 | 0 | 4341 | 10.46973 |
| 0.8B | Mixed | 0.00144598 | 132 | 1 | 4342 | 10.47593 |
| 0.8B | Single | 0.00071666 | 105 | 0 | 4333 | 10.45883 |

The two FFN arms disagree on 18 first choices at [4B](../../bench/akita-opening-chain/results/qwen4b/quality4.csv) and 92 at [0.8B](../../bench/akita-opening-chain/results/qwen4b/quality08.csv). For 4B the [difference](../../bench/akita-opening-chain/results/qwen4b/paired4.csv) in mean KL, single minus mixed, is −0.00002286 with paired 95% interval [−0.0000657,0.0000209]. The [0.8B difference](../../bench/akita-opening-chain/results/qwen4b/paired08.csv) is −0.00072932 with interval [−0.0008647,−0.0006042]. The single pair gives lower KL on all eight smaller-model windows and fewer total target hits. A lower discrepancy to the reference and success on a recorded target are different criteria. The intervals use 20000 resamples of eight whole windows with replacement and seed 346611. These windows have been used repeatedly and give no population guarantee.

## Which costs move

Compute the square root of total squared state discrepancy divided by total squared reference energy. In [4B](../../bench/akita-opening-chain/results/qwen4b/transfer4.csv), the single-pair value jumps from 0.06797 at depth 16 to 0.45500 at depth 17, dominated by wiki1 through wiki3. It ends at 0.05096, compared with 0.05084 for mixed. The final errors for [0.8B](../../bench/akita-opening-chain/results/qwen4b/transfer08.csv) are 0.01988 and 0.03261. The decoder can have isolated large changes. Neither a single state nor its norm is a substitute for the output distribution.

In [4B](../../bench/akita-opening-chain/results/qwen4b/directions4.csv), 149834 of the 294912 Q40 feed divisors and 61445 of the diagnostic k=1024 divisors exceed 2³². Every divisor stays below 2⁴⁰. The two maxima are 657515898601 and 164290914046. The latter rows have 17946 signed direction exceptions. The [exterior lists](../../bench/akita-opening-chain/results/qwen4b/addresses4.csv) reach 1553679 keys, beyond the extra block of [O0348](O0348-histogram-column.md). In [0.8B](../../bench/akita-opening-chain/results/qwen4b/directions08.csv) the largest divisor is 1685698317 and there are no signed direction exceptions. The largest [exterior list](../../bench/akita-opening-chain/results/qwen4b/addresses08.csv) has 482 keys.

The [replay and per-position records](../../bench/akita-opening-chain/research/qwen4b/README.md) examine arithmetic and distribution changes. No proof was generated. The attention and recurrent parts are continuous, no fresh answer was decoded, and the experiment sets no quality threshold. The tile reduction in [O0349](O0349-fine-prefix.md) motivates a full integer transfer with separate accounting for the increased divisors.
