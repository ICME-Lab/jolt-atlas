---
id: O0126
from: [I0329, I0331, I0334, F2347, F2348, F2350, F2351, F2352, O0125, E02567, E02568, E02570, E02571, E02574, E02576, E02577]
keywords: [attention, Q10, upper bound, cell incompatibility, clique cover, grouped channels, exact zeros]
---

# Many zero pairs must remain for any one grouped axis certificate

The [partition test](../../bench/akita-opening-chain/research/cell-conflicts/README.md) included every causal zero cell of three inputs. It checked arbitrary potentials within each fixed group and shared them across the selected pairs of one head. This permits separate choices in different heads and on different requests. The columns below count zeros that must remain explicit under one such certificate. They are lower bounds, derived from verified conflict classes, not estimates of coverage.

| Case | All zeros | Scalar | Rotary pairs | Eight channels | Rotary pairs with live crosses only | Ordering alone |
|---|---:|---:|---:|---:|---:|---:|
| p54 | 409,858 | 211,040 | 172,623 | 100,841 | 143,412 | 15,655 |
| p1024 | 208,273,568 | 80,795,072 | 57,753,836 | 28,432,334 | 39,450,043 | 3,271,963 |
| wiki23 | 206,225,892 | 101,148,352 | 73,885,745 | 34,170,203 | 53,134,275 | 2,782,497 |

The [class histograms](../../bench/akita-opening-chain/results/cell-conflicts/summary.csv) include the corresponding ceilings on omissions for two and four separately fitted masks. The [checks](../../bench/akita-opening-chain/results/cell-conflicts/audit.log) compare every head with the [observed fits](O0125-axis-screen.md). A paired group permits arbitrary functions of its two coordinates, including any basis change internal to that pair that preserves the scaled cost. Cross-group changes need their own test. The live-only variant drops conflicts unless both crosses are causal.

For p1024 the unrestricted single paired family can omit at most 150,519,732 zeros. The four tried fits selected per head omitted 659,846. This large interval prevents attributing the entire failure to the mathematical class. A clique partition is only a bound. The best fitting functions, joint feasibility of larger sets and the cost of proving their charges remain unresolved. Continue with representations that also handle dense positive regions.
