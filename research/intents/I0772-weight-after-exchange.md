---
id: I0772
from: [I0199, I0289, I0732, I0751, I0763, I0766, I0769, F5507, F5509, F5585, F5586, F5587, F5588, F5678, F5728, O0404, O0412, E05434, E05460, E05461]
keywords: [paired lanes, weighted GKR, equality suffix, delayed reduction, short carry, field dot product, fraction merge]
---

# Can the gate weight wait until after the lane exchange?

In the [two-lane fraction](I0751-gate-lanes.md), both lanes see the same equality suffix. Each computes an endpoint product v and a curvature product k after any numerator shift. Exchange k from the even lane with v from the odd lane. The even lane can now accumulate w(v₀+v₁) and the odd lane w(k₁+k₀). This replaces two extension products per pair and one accumulator per thread with an exchange, two additions and a final separation of the two messages. Keep the shape, challenge order, endpoint fallback and all physical stores.

After that exchange both scalar and fraction lanes accumulate one weighted dot. Every product uses two full base products per output coordinate, also in the rank-three basis after reusing the shared product. Use two unsigned 64-bit limbs and one 32-bit carry counter. A final [59 fold](../Akita/Fold59.lean) pays for the whole dot. Bound the counter, the correction and every tile length, including the unpaired first scalar round. A device gain depends on register use and the actual lengths. Retain a direct control, an exchange alone and a combined trial, checking packet equality before comparing loaded H100 runs.
