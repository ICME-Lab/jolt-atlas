---
id: O0177
from: [I0443, I0444, I0456, I0457, F3019, F3020, F3021, F3028, F3121, F3122, F3123, F3124, F3125, F3126, F3127, F3128, F3129, F3130, F3131, O0169, E03235, E03236, E03237, E03238]
keywords: [Qwen3-0.6B, signed accumulator, static envelope, saturation, Gram bound, common input, virtual SwiGLU]
---

# One output resists the cap-free mixed Gram test

Use all 28 layers of the [v16 matrices](O0169-virtual-mlp.md), 1024 output channels each. Require the [same normalized input ball](../intents/I0457-ffn-gram.md) of radius 2064, and a Q10 label whose magnitude is at most that of its signed rounded address. The [static calculation](../../bench/akita-opening-chain/research/ffn-gram/README.md) checked all 28 layer digests, Gate and Up maxima and old Down bounds. It used no prompts.

| Upper bound on the absolute numerator | Largest computed bound | Rows above 2⁶² | Rows at or below 2⁶¹ |
|---|---:|---:|---:|
| Capped, individual norms | 2578653051338686464 | 0 | 28671 |
| Capped, absolute Up Gram | 1331442061559955456 | 0 | 28672 |
| Identity tail, separate energy | 60038650057206901751 | 51 | 27951 |
| Identity tail, product Gram | 13025866492553477352 | 1 | 28666 |
| Identity tail, symmetric Gram | 10575177218884375258 | 1 | 28670 |

Every maximum in this table is at layer 27, output 35, counting from zero. For the cap of 32768, the worst available integer mass at this threshold rises from one to three. The safe common cap increases from 58602 to 113497 raw Q10 units. With the identity tail, the symmetric estimate is strictly the smallest on all 28672 channels in these [weight summaries](../../bench/akita-opening-chain/results/ffn-gram/weights.csv). Its bound at the exceptional output exceeds even the signed 64-bit range. Every other channel passes 2⁶².

The [bounds](../../bench/akita-opening-chain/results/ffn-gram/bounds.csv) concern sufficient inequalities. An inconclusive row need not have a violating legal input. Neither clipping rates on trajectories nor quality or runtime are implied. The quantized model would change on modifying an active cap.
