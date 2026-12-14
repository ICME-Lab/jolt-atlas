---
id: O0011
from: [I0148, O0009]
keywords: [FlashProve, qa, shared table, two readers, linear independence, nonzero minors, residual stream]
---

# Both row and column coefficients were independent across two segments reading the same qa

We verified the [public FlashProve example](https://github.com/anthropics/FlashProve/tree/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/examples/accepted-proof) using the published field and PCS. We logged matrix terms as the verifier finalized them and examined 2 pairs of qa reads by G and A and 2 pairs of residual reads by G and the next G or H. The term counts for the original 5 segments and all 4 references matched [O0009](O0009-shared-source.md). Verification passed.

The packed qa table has 2,731 rows and 96 columns. The residual table has 2,731 rows and 20 columns. In all 4 pairs the determinant formed from components 0 and 1 of the two row coefficient vectors was nonzero, as was its column counterpart. The [coefficient minors](../../bench/akita-opening-chain/results/qa-review/readers.csv) record all 3 components in the cubic extension.

In this example, scaling one reader's row or column coefficients cannot recover the other's. The observation concerns linear forms on arbitrary input tables. It establishes no lower bound for tables reachable by the model or for the number of openings required. See the [measurement procedure](../../bench/akita-opening-chain/results/qa-review/README.md).
