---
id: I0589
from: [I0588, O0290, I0152, I0178, I0437, F0721, F0722, F1019, F2980, E04183]
keywords: [GKR, endpoint reuse, projected fractions, curvature, shifted product, CUDA, sumcheck, late binding]
---

# Can every first round reuse both endpoints on the device?

The [paired-pole experiment](../observations/O0290-pole-axis.md) retained a full first message at every depth. [I0152](I0152-tree-endpoints.md) observed that the two child evaluations just sent provide the first two weighted sums. The reader checks a cubic, so preserve the exact three transmitted values. Scan only the product of differences. Keep the pole coordinate in place and avoid multiplying a correction twice. Record whether saving arithmetic matters on a GPU when the cost of memory traffic is unchanged.

At the last [fraction layer](I0437-mixed-poles.md), a new mixer replaces each numerator-denominator pair by two affine factors. Test the combined endpoint projection and common correction on both children separately. Can the first curvature use only differences in raw keys and weights? The constant from completing the product should be removed exactly once. Keep the mixing challenge after the preceding pair. Require identical proof bytes on every matched request.

A further option is to carry [I0178](I0178-checkpoint.md) into this schedule. The first-level products can be reconstructed from the packed words, whose neighboring lanes have a fixed stride. Check the lane map when eliminating more than one level. Keep the checkpoint tradeoff separate from the effect of endpoint reuse.

[F3935–F3942](../Akita/DeviceEndpoints.lean) give the corrected lane map, a counterexample for the adjacent layout and the mixed fraction transition. Both endpoint projections need the same public correction. The fresh curvature reads only key and weight differences, followed by a fold on raw sites. [O0291](../observations/O0291-device-endpoints.md) confirms a joint benefit on the H100 with byte equality. Skipping the next product layer and avoiding rereads within the same layer remain separate possibilities.
