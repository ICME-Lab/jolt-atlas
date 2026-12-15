---
id: I0196
from: [I0001, I0130, I0152, I0154, I0156, I0158, I0164, I0169, I0175, I0178, I0186, I0187, I0193, I0194, I0195, F0178, F0314, F0317, F0406, F0609, F0719, F0721, F0722, F0729, F0730, F0733, F0734, F0735, F0931, F1146, F1150, F1160, F1191, F1218, F1231, F1232, F1233, F1234, O0048, O0050]
keywords: [batched sumcheck, shared suffix, unequal points, heterogeneous depth, equality polynomial, GKR, LogUp, short witness, checkpoint]
---

# Can two levels of several independent trees finish together while the large columns stay local?

[DeepFold Appendix D](https://opencryptology.org/2024/1595/versions/20260428T172000Z.pdf#page=20) batches sumchecks for polynomials with different numbers of variables. [deVirgo §4](https://arxiv.org/pdf/2210.00264#page=8) reduces split instances across workers. [Akita](https://layerzero-labs.github.io/akita/foundations/eq-factored-sumcheck.html) factors a common equality functional. Here the earlier claims and points differ across [ten scalar](I0186-cut-forest.md) and [seven fraction](I0187-cut-fractions.md) local units. Their prover has a memory constraint within one process.

## Move the synchronization point inside the level

Keep a suffix of s coordinates in each unit i. At the penultimate level of depth dᵢ consume its first dᵢ−s rounds locally with both old endpoints. This prefix must be nonempty. At the remaining suffix each unit has a claim cᵢ, an old suffix xᵢ, and two folded columns Lᵢ and Rᵢ of length 2ˢ. At a Boolean suffix y the gate Gᵢ(y) is the product of the two columns, or the prior projection of the raw fraction merge. After fixing every prefix draw a vector λ and reduce

    Σᵢ λᵢ cᵢ = Σᵧ Σᵢ λᵢ eq(xᵢ,y) Gᵢ(y).

The first common polynomial has degree at most three in each variable. Keep each equality factor through all s rounds. At r, check the single combined gate equation with all child endpoints fixed in the transcript. Use a fresh shared interpolation coordinate u for each ordered pair. Never divide by an equality factor. If there is a wrong pair, the next level checks the individual pair again.

The child points have the form (u, localᵢ, r). Hence at the last level the old suffix of length s is identical for all units. Reduce the new low variables independently up to that suffix, including the previous u coordinate. Use new fraction projections where needed. Mix the resulting scalars with fresh coefficients. Now every remaining round is a common equality round of degree two. The last gate equation has no equality prefix. Do not carry an old multiplier from the preceding cubic. Fix all children before their last interpolation and the downstream checks. In particular, the last scalar leaves must stay linked to the shifted range reads, including scores and selected keys. The last fraction leaves use the original late coefficients and their own projected addresses.

## What the barrier costs

Both sorts of trees already regenerate their leaves. In the scalar case [the pair checkpoint](I0178-checkpoint.md) and [the low-bit grid](I0164-product-leaves.md) can still take their input from short words. Rebuilding the range buffer after the first joint tail costs another pass over the input unless the buffer is retained. Fractions can revisit their existing short source using [I0158](I0158-key-fold.md). Moving the barrier even earlier may force new full-level recomputation. Count the simultaneously retained short tails and the space of the current local proof. Include that extra pass, the time spent on weighted scans, the wire, and verifier cost. Maintain the preceding comparison boundaries, every endpoint check and every Akita opening.

With m inputs the first tail saves (2m−3)s fields and the second saves (2m−2)s. The number of children does not change. At s=16 the two independent batches with 10 and 7 inputs would save 14,848 bytes. The storage for the live tails is at most 20 MiB in the scalar batch and 28 MiB in the separate fraction batch, before scratch, sources and any allocator effects. The comparison must use the same arithmetic, small-integer inputs, model, response and machine.
