---
id: O0339
from: [I0485, I0618, I0621, I0627, I0629, I0632, I0633, O0335, O0337, F4303, F4304, F4305, F4306, F4307, F4308, F4309, F4310, E04504, E04506, E04509, E04513, E04516, E04517]
keywords: [Qwen3-4B-Instruct-2507, Qwen3.5-0.8B, tied vocabulary, exact ranking, signed split, coarse query, projected error, top twenty, exceptions, query precision]
---

# A directed quotient helps most at higher tied precision

Use the same [eight histories and matched input and output weights](O0337-tied-quality.md) per model. Each b is the number of fractional bits in the tied weight, with Q10 incoming direction, final gain and score. Hidden states between the two uses retain the previous floating-point computation. Across 8,184 fixed positions compare greedy and the complete ordered twenty. Count first-place changes against the continuous reference once per matched precision. No estimate here measures autoregressive quality or the proof of the intervening layers.

## Prices with a 16-bit low word

At every position recompute the full integer products, check the first ID against the recorded quality arm and retain smaller IDs on rounded ties. Choose the [two-tail step](O0328-gap-tails.md) for the original comparison and the [center forecast](O0335-short-quotient.md) for the auxiliary arms. Check every sufficient comparison against the exact scores. Count five bytes per signed high digit including the leaders and eight more per exact outsider. Include four bytes per ceiling and two packed bits per position for Center. Directed uses F4309 to absorb the absolute sum and residue in the old ceiling. Exclude the shared steps, leader records, tile headers and all proof costs of the additional matrix, range word and linear terms.

| Model | b | First changes | k | Original B | Center B | Directed B | Per-position choice B | Fit original / directed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4B | 10 | 87 | 1 | 2,689,512 | 10,259,233 | 2,374,755 | 2,174,286 | 8 / 8 |
| 4B | 10 | 87 | 20 | 32,364,234 | 172,372,569 | 35,989,030 | 29,822,135 | 2 / 2 |
| 4B | 11 | 48 | 1 | 27,011,581 | 7,748,213 | 6,081,225 | 6,082,248 | 4 / 8 |
| 4B | 11 | 48 | 20 | 202,001,118 | 89,710,448 | 70,215,235 | 70,216,258 | 0 / 0 |
| 4B | 12 | 20 | 1 | 491,811,939 | 39,444,159 | 37,024,257 | 37,025,280 | 0 / 3 |
| 4B | 12 | 20 | 20 | 1,216,518,985 | 284,644,008 | 265,622,255 | 265,623,278 | 0 / 0 |
| 0.8B | 10 | 87 | 1 | 557,569 | 902,025 | 649,805 | 546,995 | 8 / 8 |
| 0.8B | 10 | 87 | 20 | 7,361,861 | 15,067,673 | 10,602,635 | 7,362,762 | 8 / 8 |
| 0.8B | 11 | 39 | 1 | 2,220,315 | 1,030,085 | 886,694 | 887,717 | 8 / 8 |
| 0.8B | 11 | 39 | 20 | 24,585,624 | 14,595,018 | 12,402,084 | 12,403,107 | 7 / 8 |
| 0.8B | 12 | 20 | 1 | 16,379,778 | 2,916,059 | 2,719,666 | 2,720,689 | 8 / 8 |
| 0.8B | 12 | 20 | 20 | 118,318,967 | 32,485,371 | 30,336,429 | 30,337,452 | 0 / 2 |

Fit counts windows whose leader and outsider count together fits the current 0.6B allocation of 262,144 edges. All eight windows can still exceed another implementation limit. Per-position choice takes the smaller list between Original and Directed and adds one mode bit per position. It ignores all cost of enabling both products. At Q11 and Q12 selecting the product at each position offers no net saving here. At Q10 it helps on 4B, where each of the two choices is sometimes cheaper. For 0.8B Q10, the original is cheaper in aggregate for both policies.

## How far can this penalty alone go?

[Reconciled results](../../bench/akita-opening-chain/results/qwen35-transfer/direction-price.csv) include the four-byte absolute sum and common residue as a separate control. The relaxed column erases the whole parity allowance at the *same* step and keeps leaders on exact edges. It also permits every earlier lower ceiling. This prices an optimistic search region. It is not a proof rule. It retains the two-bit charge and its value should be compared to the centered arm before attributing a benefit to the penalty alone. Even this control costs 7,668,143 bytes for 0.8B Q10 twenty, above 7,361,861 for the original. At 4B Q12 twenty, Directed leaves 16,663,203 exact outsiders and a peak of 2,434,038 total edges in one window. The [wide word question](../intents/I0634-wide-words.md) tests the role of the displacement interval itself.

[Reproduction and detailed data](../../bench/akita-opening-chain/research/qwen35-transfer/README.md) include 392,832 list rows. A different step rule, a new exception codec or full fixed-point hidden states may change these prices. No measured CUDA speed or complete proof size is implied.
