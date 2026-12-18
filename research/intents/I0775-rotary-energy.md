---
id: I0775
from: [I0184, I0419, I0435, I0502, I0656, I0774, F1110, F1114, F2811, F3039, F4492, F5789, F5790, E05481]
keywords: [Q8 phase, rotary energy, QK spread, normalized head, sum of squares, score lift]
---

# Does the authenticated head normalization already pay for the score bound?

The [switched tail](I0774-switched-tail.md) requires a score spread established before checking the gap range. The coordinate-wise [F4492](../Akita/TwoRotary.lean) suffices to fit a signed word. Applying it independently to all 128 coordinates loses the head energy. Return to the two-dimensional estimate of [I0184](I0184-score-bounds.md).

Let S be the exact energy at the input of a head, after restoring its per-head multiplier. The checked root h obeys h²≤32S+4295<(h+1)² and the denominator D is at least 128h. Thus D²≥640² S. A pair with gains bounded by G and phase length at most 257 has squared numerator sum at most 257²G² times the pair's energy. For the signed nearest quotient z of n by D the error interval implies

    4 D² z² ≤ 6 n² + 3 D².

Sum over the 128 coordinates. A radius A works whenever 6·257²G² ≤ (4A²−384)640². Both (G,A)=(4096,2048) and (32768,16384) qualify. The score spread is then at most 2A². These bounds require every gain and every extended phase to meet the public inequalities. They do not use a measured distribution of activations.

A full application needs the registered head semantics including the root, the common denominator and both rotated outputs, with the integer lifts already established. Separately enforce the row anchor, incidence and explicit table membership. Compare these conditions with the cost of an extra energy range check.
