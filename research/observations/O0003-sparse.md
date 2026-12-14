---
id: O0003
from: [I0125]
keywords: [Qwen3-0.6B, Q10, causal attention, sparse weights, integer exponential lookup, value projection]
---

# Many position pairs could skip value products in integer attention

We measured Qwen3-0.6B Q10 on 3 inputs made by repeating the same system message. At 1,024 positions across 28 layers and 16 heads per layer, 26,836,832 of 235,110,400 causal pairs had nonzero weights after lookup. The counts were 255,422 of 665,280 at 54 positions and 2,549,268 of 10,499,328 at 216 positions.

This table permits skipping products with V for zero-weight terms. Computing the score before learning that the weight is zero still costs work. The counts do not predict nonzero rates for other texts or GPU instruction counts.

See [per-head measurements](../../bench/akita-opening-chain/results/qwen3-fold/attention-bounds.csv) and [definitions of the table and product counts](../intents/I0125-exact-attention.md).
