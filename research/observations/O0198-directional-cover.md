---
id: O0198
from: [I0099, I0131, I0132, I0133, I0204, I0485, I0486, F3303, F3306, F3307, F3308, F3309, F3310, O0059, O0197, E03454, E03455, E03457, E03458]
keywords: [Q10, output head, directional cover, candidate set, first maximum, vocabulary rows, row-first proof, sparse edge]
---

# A free anchor reduces comparisons but can spread the model reads

On the same [1001 supplied positions](O0197-coarse-winner.md), compare per-position, previously assigned and artificial [anchors](../intents/I0486-directional-cover.md). The [census](../../bench/akita-opening-chain/research/directional-cover/README.md) computes and checks every original product and tie rule. It then checks the signed displacements and exact edges on 1954 candidates including all 1710 nodes of a centroid hierarchy. A verifier would need only a chosen cut. All chosen anchors have |uⱼ|≤173. The certified energy buckets here use radius multiples of 32, with 35 nonempty buckets. The 128-unit results use the older ten buckets.

| Cut | Anchors | Ordinary comparisons | Signed lists, low + high | Extra exact pairs | Of these, unseen | Distinct unseen IDs |
|---|---:|---:|---:|---:|---:|---:|
| Single | 1001 | 152087936 | 14300 + 333 | 13299 | 12160 | 4574 |
| Earlier assignment | 693 | 105291648 | 14204 + 55 | 13615 | 12304 | 4592 |
| Same groups, mean | 693 | 105291648 | 14058 + 83 | 13402 | 12192 | 4578 |
| Minimum 110 | 612 | 92984832 | 14467 + 1 | 14100 | 12747 | 4700 |
| Minimum 80 | 565 | 85843840 | 18581 + 0 | 18510 | 16908 | 6240 |
| Minimum 50 | 528 | 80222208 | 37213 + 0 | 37945 | 35802 | 13117 |
| Price 1024 | 555 | 84324480 | 16581 + 0 | 16559 | 14887 | 5349 |

Each minimum rule uses the claimed winning score, final inputs and a public heuristic radius, with no nonwinning product needed for the proposed partition. The original assignment used full products. The last line optimizes over all 1710 nodes using all the coarse projections. See [cuts](../../bench/akita-opening-chain/results/directional-cover/cuts.csv) and [chosen nodes](../../bench/akita-opening-chain/results/directional-cover/chosen.csv).

At 80, checking the entire group at each low displacement would use 36052 direct checks. The individual test reduces that to 19511 including the 1001 winners. The partial count of 86459420 consists of one word per ordinary pair, one per signed anchor coordinate, and two words per extra exact nonwinner. It excludes the named winners, tags, counts, coefficients, Gram and list checks, padding and proof reductions. A comparison against two words per original score gives 304175872 under the same unpadded convention. The former [Q10 implementation](O0059-compact-cover.md) used different digits and actual Akita commitments.

At 110 the 4700 unseen IDs touch 109 tiles of size 1024. The [fixed block formula](../intents/I0099-row-first.md) alone prices 57475072 additional terms for a separate row-first direction with block 8. The existing embedding projection, selective direct products and their edge reduction are separate costs. At 110 there are 36 groups with more than 100 unseen comparisons, all singletons. At 80 there are 42 such groups covering 64 positions. See the [node list](../../bench/akita-opening-chain/results/directional-cover/nodes.csv). No throughput or security claim follows from this screen.
