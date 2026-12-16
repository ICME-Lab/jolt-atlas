---
id: O0132
from: [I0392, E02765, E02766, E02767, E02768, E02769, E02772, E02773]
keywords: [Qwen3.5-9B, Qwen4-35B-A3B, Gated DeltaNet, Qwen Sparse Attention, affine quantization, FP8, n-gram embedding, residual streams]
---

# The two Qwen targets share the same recurrent head geometry

This is a reading of published metadata and reference code. It covers the text decoder. It uses no weights, prompts, forward pass or timing. The model-specific tables and configuration take precedence over generic family descriptions. The linked implementations on main may change.

| Property | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
|---|---:|---:|
| Text width | 4096 | 2048 |
| Decoder layers | 32 | 40 |
| Gated DeltaNet layers | 24 | 30 |
| Other attention | 8 gated | 10 sparse |
| Q, KV heads in other attention | 16, 4 | 16, 2 |
| Head width, rotary width there | 256, 64 | 256, 64 |
| FFN | dense 12288 | 8 of 256 plus one shared, 512 each |
| Maximum configured positions | 262144 | 1048576 |
| Padded token vocabulary | 248320 | 248320 |

The [9B configuration](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json) and [35B configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) both use three recurrent layers per four layers, width-four local convolution, 16 recurrent Q/K heads and 32 value heads of dimension 128 on both axes. The input and output vocabulary matrices are untied. Both configurations name bfloat16 in text and float32 for the recurrent state. The configuration pages displayed revisions 21eca8a and a356675 respectively.

The [9B sequential reference](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L429-L484) and [35B reference](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L355-L404) repeat Q/K over paired value heads, normalize, decay the previous matrix, form a key read, add a rank-one correction and use the updated matrix for the query. Retaining a separate matrix after each position for every recurrent layer and head would take 12,582,912 and 15,728,640 entries per position respectively. These are potential proof-history sizes. Inference can reuse a live state. The chunked and sequential paths need not agree bit for bit.

## Quantized variants

The [community MLX 9B configuration](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit/blob/main/config.json) specifies four-bit [affine groups](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html) of 64 with scales and biases. It is a separate conversion. The [official 35B FP8 configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/main/config.json#L360) displayed revision fd5053e, 128 by 128 weight blocks and dynamic activations. It excludes many modules, including first-layer recurrent projections, the router, shared expert and LM head, and lists the n-gram embedding for conversion. For the [Transformers fine-grained format](https://huggingface.co/docs/transformers/v5.25.0/quantization/finegrained_fp8) distinguish E4M3 payloads, block scales and per-token activation groups. [vLLM](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b) also describes an NVFP4 KV-cache path. These data do not fix a unique rounding or inference policy. No empirical exponent or outlier distribution was inferred.

## Extra structures on Qwen4

- The [router and shared branch](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L605-L674) take the top eight probabilities after softmax and separately gate the shared output. Selected probability normalization [defaults to enabled](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py#L157). Finite-precision ties need an explicit policy.
- The [indexer](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1178-L1238) pools groups of four, normalizes and rotates the pooled key, then sums positive parts of four 128-dimensional scores with a shared key and a common scale. [Selection](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1077-L1129) has a budget for 512 complete groups and an optional unfinished tail outside that budget. On one unpadded sequence there can first be 513 complete groups at length 2052.
- The [four residual streams](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1358-L1434) mix through a width-256 bottleneck and elementwise gates. Each attention or FFN result is injected with one scalar per stream.
- The model card separates the approximately 20B n-gram table and 2B multi-token predictor from the 35B figure. The [second-layer embedding](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L691-L824) uses bigrams and trigrams with eight heads each. For the first embedding module, sum the first 16 primes above 9,999,999 to get 160,003,086. Padding to a multiple of 512 gives 160,003,584 rows of 128 values, hence 20,480,458,752 entries. Only 16 row addresses are formed per token. Context boundaries, multiplication, XOR, the distinct moduli and offsets matter for the actual indices.

See [the cross-model questions](../intents/I0392-qwen-targets.md).
