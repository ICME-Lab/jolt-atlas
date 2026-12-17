---
id: O0281
from: [I0001, I0154, I0437, I0456, I0533, I0565, I0568, I0570, I0575, I0580, I0581, I0582, F3113, F3852, F3884, F3886, F3888, F3891, F3892, F3893, F3894, F3895, F3896, O0271, O0276, O0279, E04086, E04089, E04090, E04092, E04093, E04094]
keywords: [Qwen3-0.6B, 625 model tiles, equality weight, mixed moment, direct vocabulary, star opening, deferred update, communication, Akita]
---

# The 140 projected update pairs can add one or two words on the direct path

Count only the interval from the first owner round through the last channel message. Assume the [shared direction](../intents/I0582-complement-rows.md) on complete hidden stripes of 1024 rows. The [schedule](../../bench/akita-opening-chain/results/complement-rows/ledger.csv) uses the actual 64 tied covers per method from [O0271](O0271-tied-terminal.md). The entries below are totals in 16-byte extension elements. They include any transmitted right operands and the dyadic residual. The control needs no update checks in this interval. Only the first line uses the two sets of messages from the original implementation. The other rows first mix the two original claims.

| Row and tile choices | Direct | Dyadic |
|---|---:|---:|
| Vocabulary only, separate row messages | 4858 | 8574 |
| Vocabulary only, merged rows | 3578 | 7294 |
| Cubic rows and 140 individual operands | 13178 | 16382 |
| Cubic rows then tile reduction | 5306 | 7486 |
| Tiles during owners, cubic rows, one operand | 4304 | 7528 |
| Tiles during owners, cubic rows, one or two operands | 4293 | 7507 |
| Aligned rows then tile reduction | 4666 | 7486 |
| Tiles during owners, aligned rows, one or two operands | 3653 | 7507 |

The last two lines use no Boolean coordinates in the incoming row direction. Direct then needs two coefficients per row bit. The dyadic moment uses three on all ten bits, including two where the complement can break a constant coefficient. With seven owner bits the early method leaves two panels. With nine owner bits the first round carries the updates on a corner. Direct adds just 75 words over the merged control across 64 histories when done early. This costs 16700416 padded tile pairs versus 16320 after the row. The latter costs 1013 more words across the 64. Dyadic can check all 255 late pairs in the existing eight moment tile rounds at an increment of three words per history over the merged control.

## Separate field test

Stream the [original logical matrices](O0276-deferred-updates.md), including full-width last-layer values, 149 vocabulary, 56 O, 168 Down, 84 Gate and 168 Up tiles. Use the native quadratic extension over the prime 2⁶⁴−59. Check both orders of projecting every matrix to a scalar. At one common row and channel coordinate compare a reduction using projected rows with the sum of 625 separate matrix values times their final coefficients. The [27 cases](../../bench/akita-opening-chain/results/complement-rows/field.csv) used generated inputs and fixed independent pseudorandom draws. They cover seven, eight and nine owner bits, zero, three and ten Boolean hidden coordinates, both early and late direct, and late dyadic. Every total matched. At these same draws all 2313 single-element increments had nonzero propagated discrepancy in the respective scalar tests.

The [experiment](../../bench/akita-opening-chain/research/complement-rows/README.md) uses synthetic star incidences, synthetic moment coefficients, V and other source queries, and raw model arithmetic. It omits a PCS proof, private trace binding, actual lookup linkage and the preceding transcripts. It also omits QKV. The calculations give conditional communication and algebra checks. They give no comparison of proving speed.
