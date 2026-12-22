# Fixed-point inference and model quality

## Keeping rounding reproducible

Fixed-point numbers use an integer with an agreed scale. Q40 residuals have 40 fractional bits and the Q12 shared embedding has 12. The [head layout][head] registers integer rotations and assigns a total attention weight of 4,096. Each 128-channel query, key or value head shares a scale, allowing one rounding to a signed 16-bit word before restoring it. The 1,728 three-bit exponents take 648 bytes. Related work includes [I-BERT][ibert] and [accumulator-aware quantization][acc].

## How closely does the integer model match the checkpoint?

Proof verification answers whether the integer computation is correct. A [separate numerical comparison][quality] asks how often it agrees with a floating-point reference computed from the BF16 checkpoint. We evaluated six WikiText sequences and two math sequences of 1,024 tokens each. Each path covered 8,184 prediction targets, all 151,936 vocabulary scores per target and 4,836,556,800 causal attention pairs.

| Metric | Reference | [Integer path][qualitycsv] |
|---|---:|---:|
| Perplexity (lower is better) | 7.04280 | 7.02342 |
| Correct next-token choices | 4,893 / 8,184 | 4,897 / 8,184 |
| Same top choice as reference | 100% | 8,037 / 8,184 (98.20%) |
| Mean KL divergence from reference (nats) | 0 | 0.00281633 |

KL divergence measures how much the predicted distributions differ. Of the 147 changed winners, only two had a reference gap of at least 0.5 between first and second place. This small sample establishes neither a quality improvement nor performance on free generation, downstream tasks or longer inputs. [Replay instructions][replay]

[head]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/research/intents/I0650-word-output.md
[ibert]: https://arxiv.org/abs/2101.01321
[acc]: https://arxiv.org/abs/2409.17092
[quality]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/research/observations/O0354-head.md
[qualitycsv]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/bench/akita-opening-chain/results/qwen4b/headquality4.csv
[replay]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/bench/akita-opening-chain/research/qwen4b/README.md
