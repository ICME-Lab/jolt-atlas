---
id: O0208
from: [I0110, I0147, I0480, I0493, I0495, I0496, F3365, F3366, F3367, F3368, F3369, O0205, O0207, E03527, E03528, E03529]
keywords: [Q10 normalization, ordered pairs, stride 255, exact holes, early words, Walsh pattern]
---

# Swapping recovers about one third of the ordinary misses

Use all ten archived inputs for the [state](O0204-low-energy.md) and [Q/K](O0205-rotary-rectangle.md) numerators. Pair neighboring features of the former and the two halves of each rotary head for the latter. There were 610888704 ordered pairs. The [direct image](../intents/I0496-short-pair.md) missed 4729877, or about 0.7743%, and included 4750033 hits with a second representation. Swapping the two arguments still left 3170670 pairs outside the image. See the [split by role](../../bench/akita-opening-chain/results/short-pair/counts.csv).

Consider 64 pairs at once. A codebook of 128 Walsh patterns including both orientations leaves just 35 additional escapes beyond the unavoidable 3170670. An additional 64 seeded masks and their complements suffice for every feasible choice in this replay. No choice of the order alone cures the remaining failures. At p1001 the simple public escape convention takes 747074 bytes for the state and 1101870 for Q/K. The [bank estimates](../../bench/akita-opening-chain/results/short-pair/prices.csv) are 600267 and 883928 including its indices. This excludes the dictionary comparison, zero slots, ordinary authentication and the mask-dependent linear reads.

The [replay](../../bench/akita-opening-chain/research/short-pair/README.md) also enumerated every toy triple and target for b=3 through 6 and B=(b+1)². This is a controlled check of the formulas, with no end-to-end proof.
