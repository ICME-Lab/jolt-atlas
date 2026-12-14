---
id: O0010
from: []
keywords: [Direct, shared table, two readers, joint opening, extension field projection, sumcheck]
---

# Two different reads of a shared table fit into one opening

In the [Direct experiment](../../bench/akita-opening-chain/flashprove-mixed-qa.md) before the research graph, we committed once to 3 synthetic tables of 128 rows and 512 columns. We fixed separate row coefficients, column coefficients and claimed values in a cubic extension for each reader. A fresh challenge combined the two linear relations before linear projection to a quadratic extension, 16 rounds of sumcheck and an Akita opening.

In a [retest with the corrected distribution mapping two bits to three values](../../bench/akita-opening-chain/results/qa-trits.log), separate openings for the two Direct readers took 66,758 and 66,764 bytes and a joint opening took 66,808 bytes. Totals include the opening itself and the fixed-width reduction, excluding commitments and public information. The experiment did not test real proof equations, privacy, model correctness or end-to-end time.
