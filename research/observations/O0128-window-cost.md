---
id: O0128
from: [I0327, I0335, I0336, I0337, I0338, I0339, I0340, F2364, F2368, F2374, F2380, F2381, O0111, O0119, O0127, E02593, E02596, E02597]
keywords: [Q10, clipped attention, public exceptions, recipient, shared proof, signed catalog, low bits, batch size]
---

# The preferred low width falls with the number of occurrences sharing a table

Use the [screen and independent audit](../../bench/akita-opening-chain/research/window-cost/README.md) with the [cost definitions](../intents/I0340-window-cost.md). A and B mean the two recorded clipped histograms from different layers and slots of the H100 comparison. AB is their mathematical union. A×24 repeats A and Q7 combines the seven recorded Q10 inputs of length 1024. These groups test how the pricing would change if the same table could serve their union. The original proofs did not use this layout.

## A fixed window

At 819584 possible values, [the list counts](../../bench/akita-opening-chain/results/window-cost/lists.csv) are exactly 1285 for A and 26 for B. For a group of 24 A copies the public list repeats the cost 24 times. At a fixed 512·2²⁰ values, the Q10 p1024 list has 1049 cells. The two clipped records bound all the shifted gaps on these inputs. A proof on another input must enforce its own membership and correction tests.

| Case | Live pairs | Low bits | Packed words | Padded data in bytes | Recipient in bytes |
|---|---:|---:|---:|---:|---:|
| A | 20992000 | 2 | 5248000 | 10494272 | 160292 |
| AB | 41984000 | 1 | 5248000 | 14688698 | 160680 |
| A×24 | 503808000 | 0 | 0 | 18971816 | 249342 |
| Q10 p1024 | 235110400 | 8 | 235110400 | 272637736 | 163599 |

These [signed plans](../../bench/akita-opening-chain/results/window-cost/plans.csv) preserve the three clipped optima of the [ideal representation](../../bench/akita-opening-chain/results/window-cost/ideal.csv). Each high test still has one occurrence per live pair. Each nonzero low width here requires a second argument on the packed words.

## Vary the window

Among the [screened choices](../../bench/akita-opening-chain/results/window-cost/choices.csv) the minimum of padded data alone puts A and B separately at one bit and AB at zero bits. All three use 491904 possible values. AB now has 400123 exceptions. The 10787784 bytes of padded data save 3900914 bytes relative to its fixed-window comparison, but the estimated recipient grows from 160680 to 1499533 bytes.

For all seven long Q10 records taken individually, the same search selects eight bits at 256·2²⁰. Q7 selects four low bits in pairs, requiring 1143411947 bytes of padded data and an estimated 28934742 bytes per recipient. Disallowing any public exceptions changes that choice to five bits in triples and 1506280000 bytes with 684063 per recipient. A separate 54-position input chooses eleven low bits with a list, or twelve without one. The full [width table](../../bench/akita-opening-chain/results/window-cost/by-width.csv) includes the low table, signed row data and both padded groups.

Every recipient estimate includes only the specified disclosures and the two planned Akita commitment and opening pairs. Excluded costs include binding all requests, common query synthesis, verification of the position rules, projections, row products and integer inference. The data sizes do not predict prover speed. No accelerator was used to time any of these new layouts.
