---
id: O0161
from: [I0001, I0406, I0419, I0425, I0426, I0432, O0134, O0136, O0149, O0154, O0156, O0157, E02977, E02979, E02992, E02996, E03009, E03016, E03021, E03022, E03028, E03036, E03038]
keywords: [Qwen3-0.6B, BF16, GSM8K, paired generation, integer quantization, rotary precision, quality threshold, live attention, correct answer]
---

# Two integer grids pass the exploratory five-point screen on generated answers

Use the [preselected GSM8K panel](../../bench/akita-opening-chain/research/unit-reasoning/README.md) of 256 questions and 512 sampled tokens per attempt at most. The small checkpoint and non-thinking policy, prompt template, shared noise and numerical parser are material. The primary score requires a stopped answer with a correct boxed number. A second reference stream measures seed sensitivity. The same 23080 prompt tokens enter each arm. Intervals below invert the entire paired empirical bootstrap distribution over problems, with gains and losses relative to the first BF16 stream.

| Arithmetic | Correct | Gained / lost | Difference in pp and 95% interval | Capped | Generated | Million pairs per success |
|---|---:|---:|---|---:|---:|---:|
| BF16 | 159 | — | — | 10 | 68813 | 50.882 |
| BF16 repeat | 160 | 24 / 23 | +0.39 [−4.69, +5.47] | 7 | 68064 | 49.509 |
| Compact Q10 | 150 | 18 / 27 | −3.52 [−8.59, +1.56] | 16 | 72992 | 58.764 |
| Shaped10 | 158 | 17 / 18 | −0.39 [−5.08, +4.30] | 9 | 68365 | 50.769 |
| g26 | 158 | 16 / 17 | −0.39 [−4.69, +3.91] | 11 | 69366 | 51.873 |
| Group17 | 148 | 12 / 23 | −4.30 [−8.98, 0.00] | 12 | 68512 | 54.336 |
| Group17p10 | 161 | 18 / 16 | +0.78 [−3.52, +5.08] | 7 | 67725 | 48.837 |

See [items](../../bench/akita-opening-chain/results/unit-reasoning/items.csv), [totals](../../bench/akita-opening-chain/results/unit-reasoning/summary.csv), [quality screens](../../bench/akita-opening-chain/results/unit-reasoning/quality.csv) and [finite-draw estimates](../../bench/akita-opening-chain/results/unit-reasoning/paired.csv). The exact empirical upper endpoint for Group17 is zero. Its 30000-draw estimate is one question higher. Under [I0432](../intents/I0432-quality-time.md) the illustrative 1 and 3 pp sets are empty for integer grids. The 5 pp set includes g26 and Group17p10. The position of Shaped10 relative to this boundary differs from g26 by one problem at the lower endpoint despite equal success counts. Taking the last literal instead of the boxed answer changes the 5 pp set to Shaped10 and g26. No reference equivalence follows.

## What changed in the work

[Group17 and Group17p10](O0156-unit-calibration.md) use the same six calibrated Q/K units and identical gain bytes. Increasing rotational phase precision from eight fractional bits to ten barely changed teacher-forced KL, 0.002958 to 0.002933. In free generation it gained 21 answers and lost 8, +5.08 pp [1.17, 9.38]. Under the last-literal parser the change was +2.34 pp [−1.95, 6.64]. This is one of several comparisons and the two conditions can follow different token paths. In particular, interpreting this as a confirmed ability gain from precision alone would require separate evidence.

For Group17p10 vs compact Q10 the [per-success input ratio](../../bench/akita-opening-chain/results/unit-reasoning/work.csv) is 0.8805 [0.7988, 0.9684]. The live pair ratio is 0.8311 [0.7448, 0.9249], and the single padded-tree ratio is 0.7480 [0.6474, 0.8608]. Hence a 20.33% premium per live pair would exhaust the apparent advantage for that stage, holding the observed paths fixed. Against g26, the live pair ratio is 0.9415 [0.8643, 1.0243]. This does not establish the cheaper prover. Phase digits, typed tables, overflow handling, terminal reads and the rest of the model can all change. A BF16 row supplies lengths and answers only.

Keep the 1063 remaining questions separate from selection. A proof of a fixed integer generation must also cover the specified output policy, context limits and every oversized gap. Neither an Akita proof of these samples nor a claim about a larger Qwen or Maverick checkpoint is made here.
