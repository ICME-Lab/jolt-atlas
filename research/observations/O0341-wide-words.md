---
id: O0341
from: [I0634, F4311, F4312, F4313, F4314, F4315, F4316, F4317, F4318, F4319, O0334, O0340, E04524, E04525, E04526, E04527]
keywords: [Qwen3-0.6B, integer vocabulary, wide displacement, virtual word, sparse corrections, step histogram, exact logits]
---

# A second alphabet can substantially thin the exact comparison list

Use the same Q10 once24 weights, step grid, gain, rounding, ties, supplied histories and leaders as [the device proof](O0340-gate-cover.md). The [offline pass](../../bench/akita-opening-chain/research/qwen35-transfer/wide_device.py) recomputes all scores from the archived final states, checks the top list including ties, and keeps the exact public ceiling floor. The intact displacement is floor(T/s)−eR−W·C, where T is the last rounded cutoff times the output unit minus half a unit minus one. Change the modulus of its low word from 2¹⁶ to 2ʰ. This changes neither logits nor accepted predictions.

Use the old two-sided proxy with threshold 2ʰ+10R on the high side, 10R on the other. Select the first minimum over admissible positive multiples of 8192 up to 256 multiples. Test both the old norm cap 1024 and the [extended cap](../intents/I0634-wide-words.md) with measured maximum row radius 1414. Verify every residual, high byte and marked winner. The [step records](../../bench/akita-opening-chain/results/qwen35-transfer/wide-steps.csv.xz) cover 15 histories. Three schedules duplicate another history. At h=16 with the old cap all 18 list sizes, tail populations and step digests match [the device reference](../../bench/akita-opening-chain/results/qwen3-row-cost/run78/lists.csv).

| Low bits | Greedy 1001 B | Ordered twenty 151 B | Ordered twenty 1024 B | Greedy exact products outside top | Greedy high positives |
|---:|---:|---:|---:|---:|---:|
| 16 | 157898 | 213586 | 2500542 | 11056 | 1833 |
| 17 | 43018 | 74723 | 814483 | 2811 | 294 |
| 18 | 17739 | 37955 | 373547 | 948 | 82 |
| 19 | 10295 | 25071 | 225895 | 400 | 18 |
| 20 | 7427 | 19920 | 162728 | 184 | 6 |

These [list bytes](../../bench/akita-opening-chain/results/qwen35-transfer/wide-device.csv) charge five per positive or negative high key and another eight per outsider. Use the extended cap here. At 18 bits keeping 1024 gives 18506, 41132 and 510475 bytes. At 20 bits keeping 1024 gives 17797, 40281 and 510275. The benefit of extending the domain varies across inputs. The largest observed live-key multiplicity on the greedy h=18 history is 3121. Zero padding can exceed 2²⁴ on other histories.

The [independent second descent](../../bench/akita-opening-chain/results/qwen35-transfer/wide-budget.csv) is an estimate with 16 or 32 digits, public padding, a four-byte length for the 16-digit option and unchanged native sizes. The estimate excludes any implementation-specific alignment. It can spend more than the list savings and exceed the available trace planes at small heights. Neither GPU speed nor the outcome of a new protocol follows from list bytes.
