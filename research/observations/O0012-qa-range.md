---
id: O0012
from: [I0148, I0144, O0005]
keywords: [Qwen3-0.6B, Q10, attention inputs, FlashProve clamp, qa, signed 16-bit range, sparse correction, RMSNorm, RoPE]
---

# Qwen attention inputs exceeded the FlashProve clamp, with sparse corrections above the low 16 bits

We used the same 9 Qwen3-0.6B Q10 cases as [I0144](../intents/I0144-quotient.md), with 28 layers each. We applied per-head normalization and positional rotation to Q and K from the public projections. V was taken after projection rounding. Shared K,V were counted once per KV head.

| Value | Elements | Outside ±2,047 | Outside signed 16 bits | Minimum | Maximum |
|---|---:|---:|---:|---:|---:|
| q | 426,524,672 | 44,844,399 | 511 | −41,581 | 39,524 |
| kx | 213,262,336 | 47,346,490 | 743,005 | −518,047 | 528,769 |
| v | 213,262,336 | 52,130,718 | 76,362 | −103,785 | 118,514 |

Applying the clamp in the [integer model of §11.3](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md#L304-L323) would change these intermediate values. The measurements alone cannot establish whether generated tokens would change. Verify the ranges or representation without assuming sparse high corrections for soundness.

See [per-layer distributions](../../bench/akita-opening-chain/results/qa-review/ranges.csv), [bytes per projection](../../bench/akita-opening-chain/results/attention/public.csv) and [inputs and procedure](../../bench/akita-opening-chain/results/qa-review/README.md).
