---
id: I0751
from: [I0734, I0749, I0750, F2003, F4369, F4371, F5512, F5513, F5582, O0394, E05334]
keywords: [CUDA, GKR, paired threads, register pressure, selected endpoint, cross term, equality tiling]
---

# Can two neighboring lanes carry one weighted gate?

The trace uses commutativity to score separate pairs. In GKR the inherited equality factor differs between sites. Try a different assignment. Keep the two physical components adjacent, let both lanes use the same equality weight and decide which half of the algebra to distribute from the gate type.

* A product gate needs the selected endpoint and the curvature. Lane 0 owns the left component, lane 1 the right. Exchange the left difference for the right endpoint. Lane 0 now computes the endpoint product and lane 1 the curvature. Keep their partial sums separate through the reduction.
* A fraction gate needs two cross products in each slot. Lane 0 holds the left numerator and right denominator. Lane 1 holds the left denominator and right numerator. Shift the latter numerator by the tag times the neighboring denominator after the first fold only. Retain this component order in registers and reverse it at the right-hand store. Use ordinary componentwise differences after the shift.
* At the first curvature the endpoint is known. A pair of lanes can instead split two scalar sites, exchanging one field per lane. The same assignment applies at the mixed terminal where the values themselves have to be written before the next challenge.

A block covering g consecutive suffix positions still covers exactly g positions when each of its threads advances by 128 sites. Operate only on complete warps. Keep the small tail, all transcript operations, both fallback endpoints and the verifier unchanged. Compare scalar and fraction folds, the first curvature and the last mixed writes separately. The schedule adds shuffles and sometimes more arithmetic. Lower per-thread storage alone did not predict the [carry measurements](../observations/O0394-carry-clock.md).
