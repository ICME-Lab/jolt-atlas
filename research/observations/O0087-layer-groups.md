---
id: O0087
from: [I0236, I0239, O0085, O0086, F1588, F1592, F1600, E01999]
keywords: [Maverick, grouping, layer streaming, Akita planner, Fold response, proof size, live weights, partial evaluation]
---

# Grouping two-layer model openings trades response memory for packet size

The [screen](../../bench/akita-opening-chain/research/layer-groups/README.md) prices the non-embedding products of 24 requests. All [110 catalogs](../../bench/akita-opening-chain/results/layer-groups/plans.csv) validated and resolved after reloading. The [75 choices](../../bench/akita-opening-chain/results/layer-groups/choices.csv) comprise 40 independent schedules and 35 grouped schedules for the same integer model. Each standalone profile also passed the earlier standalone control. The following subset uses one root and one source digit.

| Layers per group | n | First witness entries | Response GB | Initial dense GB | Model bytes per recipient |
|---:|---:|---:|---:|---:|---:|
| 48 | 30 | 907,175,040 | 0.134 | 28.068 | 105,668 |
| 4 | 29 | 2,904,651,776 | 0.872 | 2.844 | 283,444 |
| 2 | 30 | 4,437,137,408 | 1.577 | 3.641 | 484,376 |
| 2 | 29 | 4,476,342,272 | 1.678 | 1.745 | 471,337 |
| 2 | 28 | 5,327,380,480 | 2.080 | 1.640 | 464,456 |
| 2 | 27 | 4,732,139,520 | 1.812 | 1.588 | 469,513 |
| 2 | 26 | 4,155,139,072 | 0.906 | 1.588 | 498,325 |

GB uses decimal units. Model bytes are the planner's estimated payload plus individual model reads, three-sample messages, an anchor and the other slots' hashes for every group. For two layers and n=30 the 24 independent roots would cost 2,335,359 bytes per recipient, including 1,934,831 estimated proof bytes. The grouped proof component alone is 83,848 bytes. Neither format includes authentication of the inputs.

Among two-layer choices n=26 gives the smallest first witness and total response size. Compared with n=28 this adds 33,869 model bytes per recipient. It also increases the inner image from 375,980,032 to 756,285,440 bytes. The [accounting check](../../bench/akita-opening-chain/results/layer-groups/screen.csv) found a maximum conservative response magnitude of 1,670,760,000 over the whole screen. This uses the archived digit widths, live blocks and sparse challenge sizes. The deferred variant changes the message count, not the catalog.

## What fits at a checkpoint?

With two layers, the largest block needs 35,289,169,920 bytes for all natural weights and 19,793,965,056 bytes for eight-byte raw outputs, combining the two down contributions. Including the initial dense vectors gives 56.67 to 58.72 GB. With four layers even the smallest sum is 110.77 GB, above [the observed device capacity](../../bench/akita-opening-chain/results/maverick-products/calibration/machine.json). The latter design would have to change how long weights or raw outputs are kept to use one such GPU. These sums exclude nonlinear tables, trace commitments, later PCS buffers, temporaries and allocator effects. They are neither memory lower bounds nor measured peaks. The screen does not benchmark a grouped proof or establish a sound Fiat–Shamir transcript.
