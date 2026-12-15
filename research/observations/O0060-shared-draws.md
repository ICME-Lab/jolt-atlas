---
id: O0060
from: [I0205, O0057, F1342, F1378, F1380, F1383, F1386]
keywords: [checkpoint, Akita, lookup projection, visibility, field coordinates, soundness budget, Fiat-Shamir]
---

# The same draws inspect slack labels and advance a product tree

On the [joint replay](../../bench/akita-opening-chain/results/tree-ledger/joint/contexts.csv.xz) using the scoresall profile, the [28 layer labels](../../bench/akita-opening-chain/results/bin-checkpoint/layout.csv) used [92, 100 or 140 distinct coordinates](../../bench/akita-opening-chain/results/bin-checkpoint/coordinates.csv) at heights 64, 256 or 1,024. The first seven channels, the address coordinates and a mixer have disjoint indices within each label. A single draw can affect several labels and its product-tree check. It is incorrect to infer a separate draw per layer or to charge just the one additional exceptional value of the projection.

With the conditional losses in [the calculation](../../bench/akita-opening-chain/research/bin-checkpoint/visibility.py), two 20-bit guards jointly consume about two units of 2⁻¹²⁰. The [table](../../bench/akita-opening-chain/results/bin-checkpoint/rates.csv) gives 119 whole bits for that sum and 118 when the 140 shared draws are included once. At a local target of 124 the corresponding integers are 123 and 119. Stronger pricing of just the two comparisons has diminishing returns for this particular sum. This is a model of fresh ideal challenges, conditional on fixed sources and prefixes. These are neither measured error rates nor security estimates for the complete proof. The linked H100 figures concern only the two guarded comparisons.
