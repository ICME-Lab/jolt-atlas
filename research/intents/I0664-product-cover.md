---
id: I0664
from: [I0001, I0012, I0285, I0312, I0366, I0568, I0569, I0571, I0658, F0001, F0002, F0003, F1892, F1917, F1960, F1961, F2199, F2527, F3837, O0358, E02187, E04695, E04696, E04697, E04721]
keywords: [affine fiber, product graph, conditional rank, vertex cover, linear decoder, terminal disclosure, side information, linear observation]
---

# How many more observations make every required product affine?

[The Lean scan](../observations/O0358-theorem-transfer.md) pairs a rank lower bound for routers with the [attention argument](I0285-attention-rows.md). A second connection links the [early recovery lemma](I0012-fold-state.md) to exact image cardinalities for [shared masks](I0312-shared-fibers.md). Use these results to distinguish the number of coordinates mentioned in a plan from the number of independent field elements a prover needs to disclose.

Take a finite-dimensional input space V over a field F. Information already available is Sx for a fixed linear S. There are linear forms aᵢ on V. For each required edge (i,j) the terminal must be able to express aᵢaⱼ as an affine function on the fiber of the prior information and m extra linear observations. The remaining affine reads may use different coefficients. All points on the fiber are admitted. The question is the minimum m.

## Candidate answer

For a vertex cover C let A_C collect its forms. Charge the dimension of the image A_C(ker S), which counts only variations invisible to S. Minimize this dimension over all covers. Large covers may exploit repeated or dependent forms. Allow arbitrary mixtures in the extra observations. Is one of these covers still optimal?

To test necessity at a single base point, compare the outputs along directions u and tu for a scalar t distinct from 0 and 1. Check the exceptional binary field explicitly. For sufficiency an observed endpoint should determine the affine coefficients of every incident product by a fixed linear decoder. Determine whether the same lower bound applies to a consistent transcript of adaptively selected linear observations.

## Cost boundary

The [earlier support problem](I0569-support-rank.md) counts bilinear pairs for a chosen weighted sum, with its own placement of random draws. Here the required products are individually affine on the same fiber. That obligation is natural if observations are fixed before a freely variable projection. For a single known mixture there may be cancellations. Count only the extra observed scalars. They still require binding and authentication, and reducing the remaining affine reads to Akita openings incurs additional cost.

## Result

[F4545–F4550](../Akita/ProductCover.lean) establish the proposed budget whenever F has at least three elements. In particular the rank formula still works in a proper extension of the binary field. Over the binary field alone an unobserved square is already affine. The reason for the lower bound is local to a full fiber, so one cannot improve it by choosing a different linear decoder for each base point.

For example, take independent coordinates x,y,z, prior x+y+z and all three pair products. Every two of the coordinates still have two degrees of freedom on that fiber. Now add the prior x−y in characteristic other than two. All three coordinates can vary, but observing x alone recovers y and z, lowering the budget from two to one. There is a separate issue for adaptive choices. A fixed reachable sequence of questions has a linear kernel. To apply this result one must show the protocol admits the whole associated fiber.

The result prices the information needed to make the remaining reads affine. It leaves open how many independent bilinear operations a given projection needs when some terms are allowed to cancel.
