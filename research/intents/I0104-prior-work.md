---
id: I0104
from: [I0001, I0088, I0096, I0097, I0098, I0099, I0100, I0101, I0102, I0103]
keywords: [ZeroCheck, Sable, FlashProve, LUT-GEMM, Jolt, Akita]
---

# Which existing methods address low-bit storage lifetime and sharing partial evaluations?

Choose research directions based on costs remaining after applying existing methods to the same checks and inputs. The following covers the comparisons made here. An exhaustive novelty review is outside scope.

## Keeping digits short after challenges arrive

- [Gruen, Some Improvements for the PIOP for ZeroCheck](https://eprint.iacr.org/2024/108) separates the equality factor to reduce constraint evaluations. [Dao et al., Speeding Up Sum-Check Proving, §§5–6](https://cs.nyu.edu/~zd2131/papers/26-speeding-ccs.pdf#page=7) covers grid precomputation and interpolation across rounds and splitting equality polynomials. Start with these two when investigating aggregation before challenges arrive. Combining multiple rounds is itself a known idea.
- [Sable §9.2](https://arxiv.org/pdf/2611.14083#page=32) rereads the prime field table in round two to fold twice and switches to an extension field table from round three. Extension field coefficients remain in the constraint mixture, limiting gains from a prime field grid. [I0096](I0096-residency.md) likewise uses depth 2 as its first comparison point. Here we build directly from a three-bit table, so the comparison does not reproduce the same implementation or timings.
- [I0101](I0101-range-cost.md) tracks the preceding sum only for the digit range check and preserves the mixed message. [I0102](I0102-moments.md) evaluates four digits at a time using challenges known by round three. Coefficients remain in the extension field while possible left and right values are limited to 4,096 each. Centering values leaves only even degrees. Avoid converting all of this work using a uniform prime field multiply-add rate.
- Removing the equality factor across three D rounds leaves degree at most 8 per variable. A dense Cartesian grid has 9³=729 points, with the eight Boolean vertices zero for a valid table. This is a grid size. It cannot directly measure work relative to the 25 weighted moments needed for round three alone. Include computation for the first two stages, digit scans and group formation in the comparison. H digits of different degrees, numerical constraints and Fiat–Shamir synchronization remain.

## Avoiding fixed weight reads

- The [FlashProve protocol](https://github.com/anthropics/FlashProve/blob/main/docs/protocol.md) registers in advance, recomputes required portions during processing and shares weight checks across requests. Compare batch size, number of openings and whether weights are hidden. [I0099](I0099-row-first.md) integrates embedding and vocabulary projection within one request. Retaining a registration alone does not aggregate checks across requests.
- [LUT-GEMM](https://arxiv.org/abs/2206.09557) and [T-MAC](https://arxiv.org/abs/2407.00088) handle low-bit weights with tables. [FLUTE](https://arxiv.org/abs/2407.10960) designs offline weight layout around GPU accesses. Even after [I0097](I0097-fixed-keys.md) restores signs and exceptions, each request draws field coefficients. In [I0100](I0100-limbs.md), deferred reduction beats partial sum lookups within the same trial. Evaluate reads of the same integers without importing published speedups obtained by changing weight quantization.

## Eliminating repeated work for opening

- [Jolt’s Akita integration](https://jolt.a16zcrypto.com/how/akita.html) and [batched opening design](https://jolt.a16zcrypto.com/how/architecture/opening-proof.html) distinguish tables with different lifetimes and specify column layout, reduction to points and group order. Opening polynomials at the same point is already known.
- Akita’s [field-to-ring reduction](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/field-ring-reduction.md) and [root Fold](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/root-fold-ring-switch.md) give the equations and ordering for consistency between coefficient-packed partial evaluations and original tables folded with sparse challenges. [I0103](I0103-aligned.md) additionally checked whether a layout exists for the actual 45 groups that supplies every coordinate of these partial evaluations directly from LLM intermediates. It makes no claim that later openings can be skipped.
- The next comparison is [I0105](I0105-shared-source.md). Even with shared partial evaluation, rereading weights in another order for row contraction increases resident storage. Separate offline layout from request-time reads and test whether a single table retained for Akita can reproduce the required results.
