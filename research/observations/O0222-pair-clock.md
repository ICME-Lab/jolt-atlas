---
id: O0222
from: [I0397, I0399, I0417, I0423, I0442, I0482, I0510, I0511, I0512, F3438, F3440, F3441, F3447, F3448, F3449, F3450, F3451, F3452, F3453, O0196, O0221, E03601, E03603, E03607, E03608, E03610, E03612]
keywords: [Gated DeltaNet, dependent rounding, weak gate, matched clock, cutoff, dyadic, tie frequency, query energy]
---

# Preserving the exponent cutoff matters more than a smaller query error at that cutoff

Use the [same four 4096-step clock streams](O0221-split-gate.md) with synthetic integer drives and coordinate keys. Reproduce all 48 prime controls, change only the denominator in the dyadic arm and test the [three dependent pairs](../intents/I0512-pair-clock.md). The pooled columns include half and varied patterns at gain 16, 4194304 sites per arm. All comparisons restore common units. The weak pattern repeats unit drives with gate 1/256 on one coordinate. The hard pattern alternates ±4096 with gate one.

| Arm | Pooled write RMS | Query RMS at own cutoff | Query RMS vs cutoff 9 | Weak query RMS at own cutoff | Hard query energy bits |
|---|---:|---:|---:|---:|---:|
| Prime | 0.009149 | 0.019905 | 0.019905 | 0.008726 | 41 |
| Dyadic | 0.009138 | 0.020085 | 0.020085 | 0.008727 | 41 |
| 31+17 | 0.009138 | 0.009164 | 0.009164 | 0.012885 | 69 |
| 25+23 | 0.009138 | 0.011080 | 0.011080 | 0.015796 | 43 |
| 24+24 | 0.009138 | 0.021678 | 0.289556 | 0.022419 | 41 |

Only 24+24 uses cutoff 8. The [complete results](../../bench/akita-opening-chain/results/pair-clock/summary.csv) show that 31+17 reaches a query code of 2143297024 and needs more than one 64-bit period for its raw squared norm in the hard case. At 25+23 the corresponding peak code is 261633. The measured peak of each code in these tests fits a signed 19-bit word in that arm. Include the center and the opening geometry before relying on such an encoding.

The 31+17 pooled innovation differs from independent rounding at the very same numerator 267167 times. At 25+23 it differs 266664 times. These [same-input decisions](../../bench/akita-opening-chain/results/pair-clock/integer.csv) concern a different quantity from comparing two trajectories. A uniform model of low residues can give poor predictions here.

The [replay](../../bench/akita-opening-chain/research/pair-clock/README.md) cannot establish a time advantage, the cost of a changed downstream normalization or suitable prediction quality in either target network. In particular a short integer key of radius j exactly represents the chosen coordinate. Arbitrary directions generally lack that property.
