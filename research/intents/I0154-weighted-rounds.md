---
id: I0154
from: [I0001, I0104, I0139, I0145, I0147, I0148, I0150, I0151, I0152, F0606, F0607, F0608, F0609, F0721, F0722, F0724, F0725, O0015, O0016]
keywords: [sumcheck, FlashProve, weighted sum, equality round, GKR, quadratic, endpoint reuse, RoundFormat, proof communication]
---

# Which attention checks can use the original weighted sumcheck directly?

[I0152](I0152-tree-endpoints.md) retained the cubic messages of the earlier implementation. On the [matched requests](../observations/O0016-tree-cost.md) the two tree reductions still occupy 1,636,832 bytes for p54 and 2,750,912 bytes for p1001. They are part of the packet even after applying [a general-purpose codec](../observations/O0015-interval-transport.md) to the public side information.

## Follow the reference functional

[FlashProve §11.1](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L86-L116) defines the equality round by the linear functional (1−x)g(0)+xg(1)=S. Each product level takes two transmitted scalars per variable. Its [Lean definition](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/lean/Alg/SumCheck.lean#L64-L70) omits equality factors at previously bound coordinates. This is different from evaluating an outer equality polynomial times g. [Gruen](https://eprint.iacr.org/2024/108) and [Dao and Thaler](https://eprint.iacr.org/2024/1210.pdf#page=7) also separate the equality factor when reducing the degree of the message. The current application has no sumcheck mask. A hidden variant must account for all the additional terms of §11.1.

## Transmit the difference and the curvature

In a degree-two equality round let D=g(1)−g(0) and C be its leading coefficient. These are the same two degrees of freedom as the reference monomial coefficients (D−C,C), and

    g(t) = S + (t−x)D + t(t−1)C.

The verifier needs no inverse. The relation covers x=0, x=1 and even characteristic two as an identity. A new draw updates the running claim to g(t) without multiplying by any prefix. The last check is the unweighted gate, with both inputs authenticated by the next layer. Compare to [the cubic interpolation](../Akita/Transcript.lean), where omitting the value at 1 leaves three transmitted elements.

For the first round of every nontrivial tree layer, [F0721 and F0722](../Akita/TreeEndpoints.lean) give both endpoints to the verifier. The fraction tree must keep both numerator and denominator coordinates to apply the new projection. Check that the running claim agrees with the two projected endpoints and compute D locally. Send only C. Later rounds send D,C. In both cases the message precedes the new challenge. This additional omission uses the actual layer order and the absence of masks. It would require its own proof for the hiding sumcheck of FlashProve.

## Targets and limits

Use the [original RoundFormat](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/lean/Alg/SumCheck.lean#L318-L361) and its bound on bad challenges with this basis. Distinguish a local quadratic error bound from extraction and Fiat–Shamir security. Check nonzero incoming error, both degenerate coordinates, and honest endpoints in the standalone graph.

For a tree on 2^b leaves, the round savings are b(b−1)/2 + b−1 field elements. The first term comes from the reference equality functional, the second from the earlier unmasked pair. Use a separate transcript domain. Keep the model, signed tables, commitments, statement, all causal positions and openings. Compare actual files including changes to challenge-dependent lengths. Check verification in the original and new modes separately.

## Outcome

[WeightedRound.lean](../Akita/WeightedRound.lean) proves the basis change and the first-round substitutions. [UseRounds.lean](../../bench/akita-opening-chain/research/UseRounds.lean) applies FlashProve's own completeness and bad-challenge results at every equality coordinate. [O0018](../observations/O0018-weighted-tree.md) breaks the observed reduction into its two sources across eight full requests. The verifier with no model weights also rejected [altered public files and mode mismatches](../../bench/akita-opening-chain/results/weighted/rejections.csv).
