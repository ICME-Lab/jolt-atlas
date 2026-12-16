---
id: O0192
from: [I0435, I0471, I0474, I0476, I0477, I0478, F3251, F3252, F3269, F3270, F3271, F3272, O0188, O0189, O0191, E03394, E03395, E03396, E03397, E03398, E03399, E03400]
keywords: [Qwen3-0.6B, integer Gram iteration, registered norm, Q12, activation precision, QKV, signed value, operator certificate]
---

# Changing the normalization units in five layers keeps every raw Q12 head within one field word

Use the original BF16 snapshot with Q12 Q/K weights and Q10 hidden gains. Apply [the Gram iteration](../intents/I0478-gram-cap.md) to each 128×1024 matrix and its gain-weighted version. The [initial caps](O0189-raw-head.md) agree before adding the integer epsilon. The table counts certified R bounds at or above each threshold at full activation precision.

| Squarings | At least P | At least 2P | At least 4P | Largest cap |
|---:|---:|---:|---:|---:|
| 0 | 129 | 89 | 50 | 178,476,350,548,300,857,344 |
| 2 | 91 | 54 | 8 | 86,325,057,136,107,065,344 |
| 4 | 82 | 40 | 0 | 73,236,073,933,217,883,136 |
| 8 | 81 | 36 | 0 | 70,879,525,440,400,277,504 |

The [depth records](../../bench/akita-opening-chain/results/gram-cap/iteration.csv) include an approximate leading eigenvalue for context only. With eight squarings the median ratio to the ideal leading energy plus epsilon is 1.00550. This comparison includes the explicit rounding allowance in the bound. The [revised lattice](../../bench/akita-opening-chain/results/gram-cap/schedule.csv) requires 45 D=2 heads, whose 23,198 changes are all ties, and 36 D=4 heads. The other 591 retain direct Q12.

An alternative retains every Q12 entry. The [selected radii](../../bench/akita-opening-chain/results/gram-cap/layers.csv) are 32 in layers 0 through 22, then 27, 19, 16, 16, 16. The largest [new R bound](../../bench/akita-opening-chain/results/gram-cap/heads.csv) is 17,723,827,058,893,751,296 in layer 25. Taking 16 in all five late layers also fits. The data assume each hidden normalization error vector has norm at most 64. No assumption about the frequency of large values in a particular corpus was used.

## Candidate value projection

For denominator 65437 on V, each entry of the [value matrix](../../bench/akita-opening-chain/results/gram-cap/values.csv) is a nearest signed integer at the specified registered scale. Aggregate squared coefficient error in original weight units over all 28 layers is 0.127061 with multiplier 16, 0.037891 with 8 and 0.009458 with 4. The maximum stored magnitudes are 2141, 4282 and 8563. Direct Q12 gives 0.137017 and 2080. No claim about inference accuracy follows from an unweighted coefficient error.

All three prime variants give a per-head radius at most 1,264,344 after rounding. For r20, multiply the sum of the 16 corresponding radius and output segment norm products by 2²⁰, counting a key group twice. The result stays below 42,110,288,590,274,561. At layer 26 the quotient by J=4294639621 can still reach a bound above 9.8 million units. The [trial](../../bench/akita-opening-chain/research/gram-cap/README.md) includes a weak-product calculation assuming high corrections bounded by 127. The calculation alone does not establish that bound on the output or the next state.
