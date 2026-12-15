---
id: I0208
from: [I0001, I0167, I0169, I0175, I0179, I0181, I0186, I0192, I0202, I0207, F0884, F0887, F0888, F0889, F0890, F0979, F1032, F1333, F1342, F1417, F1418, O0062]
keywords: [monic polynomial, product tree, range check, folded counter, histogram, dyadic degree, high address bits, proof of work]
---

# Can a smaller comparison use the same GPU product passes?

[The joint work bound](I0207-guard-budget.md) makes the degree of a fixed comparison important even with abundant hashing capacity. Reuse the [separate roots](I0175-multiple-roots.md) and the public offset bits of [the upper forest](I0186-cut-forest.md). [Sable §7.3](https://arxiv.org/pdf/2611.14083#page=24) already uses chunks for multiplicities. Our first question concerns a product, its public dummy powers and the exact dyadic price of a field comparison.

## Expose window roots

At 1,024 rows use 2²⁰ words as the unit. Each of four scalar blocks has 231 real units in a padded 256-unit segment. The existing order within a block has spans 64, 64, 64, 32, 4, 2, 1. The 12 units of row normalization have a separate product. Multiply it into the last occupied partial window of the first block. Keep the address order low, offset, block and expose the highest offset bits before combining the upper roots. The two-window version has 128 and 103 units. The four-window version has 64, 64, 64 and 39. Require every histogram to match its own product. Retain the same block shift for every window within that block. This keeps all ten lower jobs and their shifts in place.

Likewise expose the high stage bits in [the padded residual tree](I0192-stage-product.md), with 4 units for each of 57 real stages. Cancel only the known factors from dummy stages and dummy count digits. Use a common nonzero shift on these windows. Keep the slot comparison independent. The proof must enforce the bit and total conditions for each counter. When two monic products have the same positive degree n, their difference has degree at most n−1. How many trial bits does this save at n = 2²⁷ or 2²⁶?

## Scope

Compare two and four windows, including the additional 32-bit counter planes, their products, Akita openings, the binding of the new roots and extra GPU memory passes. Demand the original request, model and output. A high coordinate that is shared by several lower jobs still has to feed their claims. Sampling or charging each window independently is unnecessary if a fixed discrepancy has to pass at a uniform marginal. This statement requires a genuine product at every root and a witness independent of the comparison coins.

## Result

[F1419–F1431](../Akita/WindowRoots.lean) prove the mass-based degree saving and the uniform-marginal bound including both padding factors. The [checked dependencies](../../bench/akita-opening-chain/results/window-roots/axioms.log) use only standard foundations. At local target 120 the comparison with two windows costs 19 work bits. With four it costs 18. The largest eligible powers under those prices miss the desired bound without the strict degree saving. Splitting the histograms adds 20 or 60 MiB of raw signed 16-bit count digits before accounting for the product trees or the commitment.
