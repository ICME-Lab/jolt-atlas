---
id: I0325
from: [I0144, I0184, I0185, I0264, I0291, I0293, I0321, I0322, I0323, I0324, F2295, F2296, F2297, F2302, O0043, O0119, E02530, E02532, E02536]
keywords: [fiber cover, Akita catalog, exact partition, packed address, plateau, Q10, saturation, signed witness]
---

# How does the best typed cover change the actual Akita inputs?

Use the one-label-per-address model of [I0323](I0323-fiber-cover.md) and compare a single address with packing two consecutive independent addresses into one signed entry. For width w the latter can use at most floor(√(2^w)) symbols per cell. Include one mark and require an ordinary zero for ties. Choose the residual cardinalities minimizing the sum of ordinary types. Use a separate public marker coefficient in the [reciprocal test](I0324-marker-residues.md).

## Optimization

Fix a symbol budget K including the mark. Sort distinct positive lengths with their multiplicities and append the zero tail. For each proper prefix retain the nondominated pairs of consumed symbols and histogram entries. A final block of positive lengths can use any width larger than the previous length and no greater than the first length in the block. For each included length n the count ceil(n/b) is constant until the next breakpoint. Enumerate just the smallest eligible width in each region. Prefix pruning is safe because the permitted widths for the next block depend only on the last length, and fewer previously consumed symbols always suffice.

For any prefix and remaining budget, find the least feasible width of the suffix ending with the large plateau by monotonicity. Minimize over prefix endpoints and frontiers. An ordinary alphabet row costs one bin independently of the number of different labels served by its type. Enumerate all selected windows and check the two endpoints of each. Compare small instances to an exhaustive search over sets of widths.

## Three different domains

- Use the exact integer lookup table in the five pinned Q10 registrations. The recorded maximum 761179291 covers the [nine studied inputs](I0144-quotient.md). It is a conditional control. A dense proof for a larger gap needs a different range or a prior correction such as [I0185](I0185-saturated-gaps.md).
- Include the [local 1024-position certificate](../observations/O0043-score-bounds.md) of 8560336706 under its original signed and scaling assumptions. This tests the cost of keeping all those inputs in the same table.
- Use the full clipped comparison domain through 1072693504. The supplied rounded table has 2307 positive bins of width 128. Adjacent equal outputs form a single run. This comparison uses the registered arithmetic and no measured maximum.

Use the [same shape model as I0293](I0293-plateau-plans.md), charging the entire dense count width needed for the live pair count and all packed slots in the padded mirror. Count 16 bytes per actual late tuple entry per recipient as a disclosure option. Inspect the early source, inner digits, first and recursive work, payload and padding separately. A common read layout and a complete end-to-end reduction remain open. In particular packing reduces the number of address occurrences while leaving one residual per live pair.
