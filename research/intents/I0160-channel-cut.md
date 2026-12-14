---
id: I0160
from: [I0001, I0110, I0117, I0119, I0150, I0153, I0158, I0159, F0406, F0407, F0414, F0783, F0784, F0785, F0787, O0022, O0023]
keywords: [causal attention, time projection, separable coefficients, channel binding, rotary embedding, RoPE, sumcheck, signed accumulation]
---

# Can the first seven rounds handle all remaining linear planes without folding each full table?

[The two quotient reads](I0159-quotient-reads.md) operate in a different direction from most of the [other terms](../../bench/akita-opening-chain/research/qwen-fold/qa_reads.rs). In the shared attention proof, 24 raw Q and K planes per layer enter both linear and quadratic expressions. Another 96 planes appear only linearly. For this question leave the quadratic planes and all quotient reads as they are.

## Where to apply the earlier results

Use the [BATT contraction](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/blocks/iop/batt.h#L52-L56), the [earlier projection rule](I0117-low-projection.md) and the [change of active coefficients at a round boundary](I0119-weight-basis.md). Compare with a second pass in [Time-Space Trade-Offs for Sumcheck](https://opencryptology.org/2025/1473/versions/20260428T172000Z.pdf#page=24). The proposed split uses information from the actual Q10 layer, including the transpose of the signed half-turn already used in the local checks. It does not change the rounding relation or the commitment layout.

## Two different contractions

Before the first time coordinate is bound, a separable term on a plane x is a sum over rows i and channels c of x(i,c) a(i) b(c). Compute L(c)=Σᵢ a(i)x(i,c) for that term. At every trial point of the seven channel rounds the time weights remain fixed. Fold L with its own b. The expected number of such terms per layer is 288.

| Plane class | Planes | Separable terms | Other coefficient |
| --- | ---: | ---: | --- |
| Normalized queries and keys | 24 | 48 | One rotary scalar per head |
| High normalization remainders | 24 | 48 | None |
| Rotated queries and keys | 24 | 80 | None |
| Values | 8 | 48 | None |
| Rounded output | 16 | 64 | None |

In the normalized planes, a further term multiplies each xₕ(i,c) by a coefficient γₕ R(i,c). The public rotation table R can couple time and channel. Do not assume that it factors. Instead contract the head index to form Y(i,c)=Σₕ γₕ xₕ(i,c) and fold just Y and R for seven rounds per layer. This step requires the same R for every participating head. Keep different layers separate.

## When the time point starts to change

After the seven choices r, compute v(i)=Σ꜀ eq(r,c)x(i,c) from the original signed planes. Return to the individual coefficient vectors and v for the remaining rounds. The earlier L vectors would generally lose information at this point. Require the same terminal claim, the same evaluation order and identical public files. The original 24 energy planes and the two quotient projections still run through the same round transcript.

Account for reading the original low words and corrections twice, projecting each independent term, storing Y, recovering v and updating coefficients. At T=1,024 the 96 affected planes contain 352,321,536 low words. Their channel rounds originally visited 349,569,024 adjacent pairs across 28 layers. Projection would reduce that to 4,665,472, with 2,994,733,056 signed coordinate products before and after these rounds. Count phase times including those extra operations. The maximum live bytes from the changed arrays need not determine the peak of the complete prover.

## What the experiment changed

[F0792–F0800](../Akita/ChannelCut.lean) cover the two kinds of contraction, their cutoff, signed bounds and operation counts. [The new prover](../../bench/akita-opening-chain/research/qwen-fold/qa_channels.inc) restores one time vector per plane only after the seventh binding. [O0024](../observations/O0024-channel-cut.md) compares the read, full run and footprint intervals. [I0161](I0161-state-words.md) targets arrays retained through an earlier peak.
