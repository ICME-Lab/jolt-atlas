---
id: O0068
from: [I0215, F1459, F1461, F1463, F1465, F1466, F1467, O0062, O0065]
keywords: [sumcheck, transcript order, interpolation, degree ledger, conditional work, rounding]
---

# Only 104 fallback calls lie outside the compressed univariate steps

On the original p1001 full-vocabulary proof, [the ordered join](../../bench/akita-opening-chain/results/round-prices/calls.csv) matched all 260 fallback calls. For 156, the previous payload at the same site contains precisely d extension elements for the interpolation of degree at most d. Their degrees sum to 782. The 33 degree-nine steps run in order 0 through 17, 24 through 32, then 18 through 23. Sorting by identifier would rearrange the proof.

Under [the stated transition assumptions](../../bench/akita-opening-chain/research/round-prices/README.md), the resulting local prices sum to 1,002 field units with independent tags or 1,018 with short ones before adding work. The original reserve-based model assigned 20,744. The [subset at local 124](../../bench/akita-opening-chain/results/round-prices/prices.csv) costs 2,384 expected trials in the older model, 12 with independent tags and 10 with the short tags. At 128 all 260 receive a positive price. The short variant costs 1,664 trials and leaves 153.09375 units of 2⁻¹²⁸, compared with 38,144 trials and about 130.935 units in the fallback model. The latter rounds many exact powers of two up by another work bit because the field order is slightly below 2¹²⁸.

These sums exclude the other 4,270 application calls and Akita. Two 32-unit assumptions remain in both alternatives. The conditional classification of the other calls does not establish all the fixed-error, continuation, extraction and random-oracle hypotheses. The [formal results](../Akita/RoundPrices.lean) concern transitions under their individual assumptions.
