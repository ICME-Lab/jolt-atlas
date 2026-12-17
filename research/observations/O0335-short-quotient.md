---
id: O0335
from: [I0615, I0618, I0621, I0627, O0321, O0324, O0328, F4281, F4285, F4286, E04480, E04481, E04486]
keywords: [Qwen3-4B-Instruct-2507, Qwen3.5-0.8B, Qwen3-0.6B, centered quotient, tied vocabulary, two-tail histogram, integer projection, row parity]
---

# A centered auxiliary quotient shortens Q11 comparison lists

Fix the [existing directions](O0321-tied-scale.md), learned gains, exact scores and ranking rule. Use the [centered product](../intents/I0627-short-quotient.md) solely to certify easy comparisons. The 4B and 0.8B panels have twelve synthetic directions each. The nine 0.6B controls use final directions from the previous Q10 prover, also rescored with hypothetical alternative projections. Every bit count b in this comparison denotes fractional bits of a tied weight. The gain and incoming normalized direction each have ten fractional bits.

## Charge the actual lists

Let V = floor(W/2), H = 4V+1, c = (Σ C) mod 4, J = (H·C−c)/4, and B = ceil(‖W‖/2) per row. Use D = ceil(√n) in the bound on ‖2W−H‖. For each exact raw score S and last acceptable raw threshold T, feed floor((2(T−S)−D ceil(‖Y‖))/4) and B to the [two-tail forecast](O0328-gap-tails.md). Then compute the chosen short products and the permitted [lower ceiling](../intents/I0618-lower-ceiling.md). Charge five bytes per signed high-word record including the leaders, eight more per exact outsider, four per ceiling and two packed bits per centered position. Exclude the shared step, leader records, fixed tiles and all other proof components.

| Model and b | Greedy original | Greedy center | Ordered 20 original | Ordered 20 center |
|---|---:|---:|---:|---:|
| 4B 10 | 65,323 | 120,115 | 218,065 | 675,131 |
| 4B 11 | 465,559 | 149,349 | 984,425 | 487,374 |
| 4B 12 | 2,550,687 | 603,724 | 3,416,551 | 1,255,205 |
| 0.8B 11 | 73,766 | 19,856 | 175,030 | 90,015 |
| 0.6B 10 | 1,590 | 1,724 | 17,652 | 21,013 |
| 0.6B 11 | 9,827 | 2,609 | 77,111 | 30,448 |

At 4B Q11 both rankings favor the center on all twelve directions. Greedy positive displacements drop from 27,877 to 5,665 and exact outsiders from 25,082 to 9,301. The finite grid with a free choice of step gives 149,349 and 486,318 bytes for the center. The grid includes the forecasts. This comparison isolates a sufficient condition on fixed integers and gives no evidence that the Q11 grid itself preserves quality or that these distributions match a trained decoder.

## Registration and controls

The 4B Q11 [registration scan](../../bench/akita-opening-chain/results/qwen35-transfer/quotient-grid.csv) found 194,429,123 odd entries. A signed nine-bit V and a bit per coefficient recover W. A separate parity plane takes 48,619,520 bytes before padding and commitments. An additional dense signed 16-bit projection would take 777,912,320 bytes. Applying both projections, authenticating their relationship and reading short queries can erase the list benefit. The packet in [O0334](O0334-count-planes.md) still uses the previous Q10 path.

[Per-choice results](../../bench/akita-opening-chain/results/qwen35-transfer/quotient-best.csv) include twice the quotient, the odd shift and a per-row choice. The two latter arms adjust query parity. [The script](../../bench/akita-opening-chain/research/qwen35-transfer/quotient.py) checks all rows at 63,910 candidates, the earlier step and ceiling records, the integer lift ranges and 640 signed parity cases. In the [summary](../../bench/akita-opening-chain/results/qwen35-transfer/quotient-summary.csv) old and list_B omit ceiling and residue charges, while total_B includes them. These counts do not measure CUDA time or proof sizes.
