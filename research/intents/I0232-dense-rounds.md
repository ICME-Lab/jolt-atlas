---
id: I0232
from: [I0001, I0225, I0227, I0230, I0231, O0081, O0082, F1562, F1563, F1564, F1570, F1572, F1576, E01943]
keywords: [H100, independent verification, quadratic sumcheck, model projection, working set, sparse Fold, Prime64Offset59, Maverick]
---

# Can the full shared quadratic reduction and both W13 scans fit on one H100?

Preserve all 373 individual projections through the partial cut. Use the 16 gate and up destinations and the five down destinations in their respective 15 and 24 column groups. Keep the other 13 polynomials as singleton families whose inputs can differ. Compare every projected coefficient, partial, terminal and response of polynomial zero with [the host control](../observations/O0081-bank-points.md) before interpreting timings. Check actual row pieces against the [GGUF index](../../bench/akita-opening-chain/results/maverick-routes/source.json), including zero padding.

First isolate the complete arithmetic using reproducible synthetic weights of the signed range in the same physical layout. A second pass must regenerate all weights even when the first pass cannot retain them. To exercise dense capacity while retaining independently computable terminals, let the local vector for slot s and family f have entries

    Xₛ(f,u) = αₛf eq(zₛ,u).

At a local terminal r this is αₛf times the product of ((1−zᵢ)(1−rᵢ)+zᵢrᵢ) over i. These are diagnostic inputs. They exclude constructing the routed projections from the actual inference trace. Check one residual per slot, draw common challenges from the ordered vector of 24 message digests at each step, and compare every slot's result with its own inputs and the individual model evaluations. Check sensitivity to changing a local claim, a peer digest or a model read. No soundness or privacy follows from the diagnostic hash schedule.

Extract and retain the extension partials after eight rounds. Read the separate deterministic sparse shifts for the fresh Fold only in the second traversal. Check the signed response interval and evaluate independent reference entries outside the GPU. Measure memory, timing, host work and transfers explicitly. Exclude compression and registration from the synthetic pass. The [Ω-only comparison](../../bench/akita-opening-chain/omega/README.md) includes real inference and proofs, so use it as a scale reference for further decisions.
