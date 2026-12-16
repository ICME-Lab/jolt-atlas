---
id: I0386
from: [I0231, I0296, I0303, I0383, I0384, I0385, F0010, F2071, F2130, F2131, F2132, F2616, F2617, F2619, F2627, F2629, E02442, E02737, E02743, E02744]
keywords: [known weight matrix, twisted registration, short kernel, exceptional set, Frobenius, fixed model, image equality]
---

# Which assumption identifies the twisted response with the registered model?

Use a fixed known weight source W and an already bound input query X in the [twisted test](I0383-twisted-channels.md). The submitted response z may be arbitrary for every challenge c. Write z⋆ for the response a reduction can calculate from W and c. Require equality of their images under the same linear map H. [F2619](../Akita/TwistedChannels.lean) computes this target from registered inner images of the twisted blocks. It does not supply authentication of the images or their decomposition in the recursive proof.

## Known source

Let size be subadditive for differences. Bound the submitted response by M. Choose a possibly larger bound N for z⋆ and a set E that covers its failures. On every exact accepting branch outside E, differing responses would yield a nonzero kernel vector z−z⋆ of size ≤M+N. This is a local computational alternative. A concrete reduction must have the actual bounded responses to produce that vector. For a statistically short response, coverage of E matters even when dishonest submissions never exceed M.

## Order and counting

1. If first taking a row contraction, fix all input and output claims determining the row residual before its independent symbols. A fixed discrepancy surviving in one field factor disappears there with probability at most the reciprocal of the alphabet size when differences are units.
2. Conditional on an incorrect contracted result, fix all lag values with the middle set to the Frobenius image of that result. The middle discrepancy is still nonzero in the same factor. Draw the short word once.
3. On every accepting branch outside E, either the kernel alternative applies or the true response satisfies the submitted equation. Subtract [F2617](../Akita/TwistedChannels.lean). The resulting lag polynomial has at most the [pivot allowance](I0385-short-kernel-grid.md) of accepted words.

For a full alphabet B on 2m positions and d=D+1 blocks the resulting fraction is bounded by

    (|B|^(4D) + |E|) / |B|^(2m).

The first row loss, other opening checks and any repeated attempts are additional. A support-restricted sampler can use [F2628](../Akita/ShortKernelGrid.lean) with its own numerator and denominator. One large worst-case N may make the kernel alternative too expensive. A public test on the norm of the honest response would allow a smaller N without needing an extremely small tail, at the price of rejecting some challenges.

See [F2631–F2635](../Akita/KnownTwist.lean) and [axiom inspection](../../bench/akita-opening-chain/results/known-twist/axioms.log).
