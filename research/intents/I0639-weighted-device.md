---
id: I0639
from: [I0001, I0152, I0154, I0542, I0588, I0589, I0592, I0593, I0599, I0638, O0018, O0290, O0295, F0730, F0733, F0738, F3928, F3938, F3940, F3957, F3958, F4362, E04578, E04579, E04580, E04581, E04582]
keywords: [weighted round, sumcheck, GKR, endpoint reuse, homogeneous coordinates, two poles, count roots, CUDA Graphs]
---

# Can the device send the two reductions already in registers?

[O0018](../observations/O0018-weighted-tree.md) saved a field per equality coordinate and another at each inherited pair. The GPU implementation instead retains the old cubic on the wire even after [I0592](I0592-fold-carry.md) reduced its internal work to one endpoint and one curvature. Reconsider the interface after [I0638](I0638-mixed-slabs.md). Retain the actual function, all calls, Q10, policy, registration, projection and the three commitments. The inference and the Fiat–Shamir computation must stay on the GPU.

## Use the selected endpoint directly

In [I0154](I0154-weighted-rounds.md) the transmitted difference and curvature describe a quadratic whose endpoint average at x is the current claim. The fused kernel accumulates the left endpoint U if x≠0 and the right one otherwise. It already has the curvature Z. Let the reader store A=B·S with B≠0. Take h=x and t=r at a nonzero coordinate, h=1 and t=1−r at zero. After receiving U,Z and drawing r use

    B′ = hB
    A′ = tA + (h−t)BU + B′r(r−1)Z.

The denominator stays nonzero even if an equality factor in the old cubic vanishes. Show that every message choice agrees with the degree-two form for one fixed difference before r. Connect the local false-claim count to the existing conditional ledger. At layer starts inherit the two endpoints, so only Z is needed. The count table starts from a full vector, which must be split on the low bit first. The initial fraction parent has depth zero. Retain its full terminal check and subtract the projection constant for each inherited factor endpoint only at the final transition.

## End on centered operands

The final word layer carries the variance of two public shifts on every selected endpoint. Its remaining pole coordinate is redundant if the final scalar checks the centered product plus this variance. Prove that a fresh child fold gives the same raw read, including marks and padding. Keep the count and inner layers separate. Check the independent device paths, complete request boundaries and rejection cases. Compare the marginal saving at each height against the [mixed slabs](../Akita/MixedSlabs.lean). This is an unmasked protocol. No step changes the native opening assumption.
