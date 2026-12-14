---
id: O0001
from: [I0144]
keywords: [Qwen3-0.6B, Q10, causal attention, score gap, rounding remainder, 16-bit lookup]
---

# Attention score gaps fit 32 bits and rounding remainders fit 16 bits in this sample

We examined 9 inputs of 54, 216 and 1,024 positions on the fixed Q10 integer model of Qwen3-0.6B. Each input covered all 28 layers with 16 heads each. For position pairs inside the causal mask, we computed the gap D from the row maximum and the two quantities H,J bracketing output rounding.

- D peaked at 761,179,291. The quotient of D by 2²⁰ reached at least 512 for 7,668 pairs and at least 1,024 for 0 pairs.
- The larger of H and J reached 34,913 overall. Equality at the rounding boundary occurred.

In this sample, splitting D into two 16-bit halves lets both use the same lookup table as H,J. Longer contexts can increase the denominator. There is no bound here for arbitrary inputs.

We aggregated max_gap, ge512, ge1024, round_max and rounded_ties from [4,032 per-layer and per-head records](../../bench/akita-opening-chain/results/attention/quotient.csv). See the [measurement procedure](../../bench/akita-opening-chain/research/attention/measure.py) and [definitions](../intents/I0144-quotient.md).
