---
id: O0230
from: [I0515, I0516, I0517, F0047, F3471, F3473, F3476, F3477, O0226, O0227, E03639, E03640, E03643]
keywords: [stage permutation, honest overflow, RMSNorm, lane energy, Qwen3-0.6B, centered projection]
---

# Spreading the first positions across time lanes on complete traces

Reconstruct all X,Y for the ten [Q10 histories](O0227-centered-lanes.md). At physical time τ=t XOR s for zero-based stage s, sum the integer energies of both roles in each lane τ mod m. Include every input and pad to the next power of two T. Compute the base-two logarithm of the [honest overflow bound](../intents/I0516-centered-lanes.md) with K=2²⁶−1 and 128 independent bits per row. This is a calculation from the energies under a randomness assumption. It does not count actual failures.

| Cap on m | Worst log bound for chronological order | Worst with stage XOR | Worst with XOR by twice the stage |
|---:|---:|---:|---:|
| 64 | 0 | −82.02 | −50.90 |
| 128 | 0 | −111.93 | −78.50 |
| 256 | 0 | −135.79 | −78.50 |

Use m=min(cap,T). The results include wiki23 with the same token twice at the beginning. Short histories limit how far a large multiplier can spread the stages. For p54, p216, p1001 and wiki23 recompute the alternative normalization on the same X. The worst log bound at the 256 cap with stage XOR changes from −135.785500 to −135.785440. For both arithmetic choices, rounding the number of packed high polynomials up to a power of two gives 4, 4, 8 and 8 respectively. The occupied addresses themselves depend on the rule.

See the [drivers](../../bench/akita-opening-chain/research/centered-normalization/README.md), [all permutations](../../bench/akita-opening-chain/results/centered-normalization/geometry.csv) and [independent packing](../../bench/akita-opening-chain/results/centered-normalization/reference.csv). An honest tail bound does not bound a malicious acceptance probability, the cost of an opening or the behavior on unseen traces.
