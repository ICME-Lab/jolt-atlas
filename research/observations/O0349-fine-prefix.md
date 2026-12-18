---
id: O0349
from: [I0644, O0313, O0315, F4421, F4422, F4423, F4424, F4425, F4426, F4427, F4428, F4429, E04619, E04622]
keywords: [Qwen3-4B-Instruct-2507, Qwen3.5-0.8B, virtual SwiGLU, Q40, range bound, signed accumulator, static correction]
---

# A full pair at Q40 fits the 4B update budget

Use the language tensors of [the two pinned checkpoints](O0337-tied-quality.md). Fold each learned post-attention gain into the Gate and Up columns before rounding, including the offset of one in the smaller model. Take nearest integers with positive half ties. Gate has 10 fractional bits, Up and Down have 12. Each direction h uses k=256 and each Gate activation uses eight fractional bits. In contrast to the [fixed Q34 comparison](O0315-short-grid.md), a single product now carries all 24 weight bits. Each contribution to the prefix therefore has 40 fractional bits. These are scale exponents. A coefficient can require a longer signed word.

For each block bound every projection using J=floor((n(2k²+2k+1)−1)/2) and b(w)=floor(√(J‖w‖²)). By [F4424–F4426](../Akita/FinePrefix.lean) the Q40 addition at any output i and any subset of hidden channels has magnitude at most

    Cᵢ = Σⱼ |Dᵢⱼ| b(Uⱼ) floor((b(Gⱼ)+512)/1024).

Assume the prescribed activation satisfies the magnitude inequality for all integer addresses, including the exterior branches. This uses only a valid crossing and the registered weights. No frequency or activation histogram enters the bound. The [static sweep](../../bench/akita-opening-chain/research/qwen4b/README.md) computes each sum as an integer.

| Quantity | Qwen3-4B-Instruct-2507 | Qwen3.5-0.8B |
|---|---:|---:|
| Blocks | 36 | 24 |
| Up entries | 896532480 | 88080384 |
| Signed 16-bit exceptions in Gate / Up / Down | 0 / 54 / 0 | 0 / 0 / 0 |
| Largest Gate bound | 140197165 | 17592839 |
| Largest Up bound | 685282967 | 38733498 |
| Largest bound on Up times label | 63435395721751 | 434118376278 |
| Largest Cᵢ | 8932348962852928754 | 18905092951632664 |
| Output coordinates with Cᵢ ≥ 2⁶¹ | 2565 | 0 |

The [layer ranges](../../bench/akita-opening-chain/results/qwen4b/channels.csv) show a single 4B exception at block 34 and 53 at block 35, counting from zero. The range [−45458,51570] permits a signed low word and a fixed correction of ±65536 at each exception by F4427. A verifier needs the registered corrections in every affected linear form. The [output ceilings](../../bench/akita-opening-chain/results/qwen4b/scale.csv) peak at block 35, coordinate 4. This bound exceeds 2⁶², yet leaves space for a previous coordinate below 2⁵⁷ in signed 64 bits.

A local direction certificate decodes a small coordinate from its own digits. F4421–F4423 and F4428 lift the modular equation across adjacent decoded states when the independently bounded update plus 2⁵⁸ is below the prime. Thus a loose independent bound on the increment need not also satisfy the tighter local source premise. This does not ensure that every true state admits the digits or a passing point of the specified ladder.

Counting only the [large projection rectangles](O0313-cross-width.md), F4429 removes 6840 squares of side 512 in 4B, or 1793064960 signed slots. Four capacities of 2³⁰ suffice by count, compared with six for both faces. This excludes auxiliary tensors, alignment, any changed residual checks and the proof cost of openings. The smaller model stays in one such capacity in both cases. These counts give no device time, peak memory or quality result.
