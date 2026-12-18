---
id: O0363
from: [I0679, I0680, F4677, F4682, F4683, F4684, F4685, F4686, F4687, F4688, O0362, E04788, E04790, E04791, E04792, E04793, E04794]
keywords: [base-24 digit ranges, finite witnesses, centered public digit, high correction, complete enumeration]
---

# A narrower high digit changes which response biases are possible

The [previous obstruction](O0362-bias-span.md) allowed −12 in the most significant public digit. This calculation restricts that digit to [−11,11], leaving the other thirteen in [−12,11]. Fix a total of 2849 absolute weight digit units over three positions, a signed 16-bit output including −32768 and field recomposition at 24 modulo 2⁶⁴−59.

The search used the four profiles of [I0680](../intents/I0680-centered-top.md). For a candidate multiplier subtract the repeated shift from the desired multiple. Divide by the positional factors to separate a prospective high word from the thirteen remaining digits. The nearest lower string with digits in [0,8] follows by reducing the first excessive digit to 8 and filling the rest with 8. Reflecting about the all-eights string gives the upper option. The two ends allow a small adjustment. The search only has to find working choices. The Lean file contains all required witnesses and checks them without assuming the search is correct.

Run `python3 -B analysis/transfer/bias_templates.py` in the research directory. [The checker](../analysis/transfer/bias_templates.py) reads the numerical tables directly from the [Lean source](../Akita/BiasTemplates.lean). It forms each repeated shift as a sum of individual powers, reconstructs every digit and checks the exact integer equation. It independently inspects all 4,062,675 triples of nonnegative masses summing to 2849. Let K=L₀+L₁ and R=L₁+L₂.

| Case | Mass triples | Largest abs v and T used over all 2850 starts | Available symmetric radii |
|---|---:|---:|---:|
| R<7 | 28 | 0 and 18,467,044 | 0 and 18,800,051 |
| 15≤K<2300 | 2,646,030 | 4,250 and 34,773 | 6,050 and 36,803 |
| K<15 | 120 | 687,779 and 1,385 | 779,625 and 1,428 |
| K≥2300 and R≥7 | 1,416,497 | 71 and 632,622 | 77 and 640,043 |

The counts are for the partition, with each numeric profile tested separately over the full range of starts. They are neither probabilities nor a model measurement. No per-request message, hardware arithmetic schedule, security estimate or improvement in language modeling quality follows from this enumeration.
