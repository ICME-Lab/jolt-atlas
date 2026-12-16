---
id: O0217
from: [I0147, I0161, I0492, I0500, I0501, I0504, I0505, F0669, F0670, F3338, F3410, F3411, F3412, F3413, F3414, O0005, O0007, O0204, O0216, E03566, E03567, E03577, E03578]
keywords: [Q10, energy guard, residual stream, outlier, adjacent state, sparse endpoint, public high part, range]
---

# One selected channel sufficed on every edge that needed a check

On the same [ten Q10 histories](O0204-low-energy.md) as the earlier sparse endpoints, check the original energies for 57 stages, every adjacent change and every high part. The [new guard](../intents/I0505-energy-guard.md) assumes a preliminary signed bound. It uses only the original full energy S and the public high parts to choose coordinates. First try no coordinate. Then order channels by the sum of their two certified lower charges. Require a direct signed check at both endpoints of each chosen channel. Omit duplicate checks on an endpoint touched twice.

Of 473872 adjacent position pairs, 553 exceeded the initial sum-of-radii limit. Every such pair passed with one selected channel. They gave 564 distinct checked positions among 493910016 state coordinates. The earlier rule marked 310 sites, plus 219641 extra row energies. Under the [public convention](../../bench/akita-opening-chain/research/energy-guard/README.md) the incremental data fall from 9010241 bits to 9024 bits, excluding serialization. The largest individual request needs 100 signed endpoints. See [pairs grouped by step](../../bench/akita-opening-chain/results/energy-guard/steps.csv) and [request totals](../../bench/akita-opening-chain/results/energy-guard/costs.csv).

For p1001, 51 of 57344 edges need a coordinate, giving 52 distinct endpoints. The old charge is 41·27621+16·51=1133277 bits. The new charge is 832 bits. With the [128-lane preliminary response](O0216-block-filter.md), the two incremental data items take 65536+104=65640 bytes. The earlier projected list and energy guard took 1250196. Every prompt and supplied target stays fixed.

The certificates concern the recomposed state and its update. Unmarked low words still need care if a rule uses the low part separately. Neither incremental figure includes the high directories, original energies, authentication, framing, other proofs or a provision for a failed preliminary filter. This comparison cannot establish proving time or a bound for future inputs.
