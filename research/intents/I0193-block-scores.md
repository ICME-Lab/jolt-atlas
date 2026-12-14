---
id: I0193
from: [I0001, I0149, I0150, I0156, I0158, I0159, I0166, I0169, I0174, I0175, I0182, I0185, I0186, I0191, I0192, F0178, F0534, F0609, F0692, F0702, F0703, F0757, F0784, F0785, F0859, F0925, F0926, F0931, F1076, F1078, F1087, F1184, F1191, F1201, O0042, O0050]
keywords: [sumcheck batching, grouped-query attention, shared point, centered scores, selected key, channel projection, affine terminal]
---

# Can all score checks inside a single product tree end at one pair?

[O0050](../observations/O0050-score-points.md) identifies a common point inside each range tree. [FlashProve §11.3](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md#L633-L653) already puts key heads in the sumcheck domain and passes the result of a selected read to the address check. [Jolt](https://jolt.a16zcrypto.com/how/optimizations/batched-sumcheck.html) combines related sums before running their common rounds. Keep the Q10 mirrored triangle, the signed quotient reads and the selected-address proof. Preserve each tree's own fresh mixer. The quotient label and any 33rd-bit correction have to be authenticated at exactly the same point as before.

## Where the weights belong

Write aⱼ for the high weight of the gap call within the packed tree, gₕ for the low point's head weight, Qⱼₕ for the rotated query and Bⱼₕ for the centered linear read of K using that query's selected key. The gap contribution of one tree is

    G = Σⱼ,ₕ aⱼ gₕ Σₜ,꜀ Qⱼₕ(t,c) Bⱼₕ(t,c).

Prove one scalar G before the tree mixer. Run the ordinary quadratic rounds on channel then time. Factor out aⱼ gₕ until both axes are bound. On the remaining head and call cube take Aⱼₕ = aⱼ gₕ Qⱼₕ at the bound point. Pad A and B by zero for unused call addresses. Run the remaining quadratic rounds on A and B. Interpolate A as a single table. [F1184](../Akita/GateProjection.lean) explains why separately interpolating its factors can change the result.

Transmit the two endpoints before two new independent coefficients. At the terminal, with high weights eⱼₕ, the query gets coefficient eⱼₕ aⱼ gₕ times the first new coefficient. The centered key and its address correction both get eⱼₕ times the second one. This leaves the [selected-key projection](I0166-selected-keys.md) intact even for two heads sharing a KV head but selecting different keys. Keep the first-moment coefficient of each signed quotient and the support of the saturation correction unchanged.

Derive a bound for an adaptive difference transcript with these endpoints. Distinguish the conditional check of G from the accuracy of the later Q, K and selected-value relations. Include an explicit example showing why a projected product need not equal a product of projections and why the high weight cannot be computed from a dense enumeration of just the gap calls.

## Scope

For m gap calls in one tree and b = log₂(T)+7 the new length is 3+2(b+4+⌈log₂ m⌉) extension elements. The three shapes predict 24,368, 26,656 and 26,064 fewer bytes before the Akita argument. Joining all trees could save a further 3,072 bytes in the last case. It would change when the total is bound and retain up to 1,792 MiB of pairs together. The per-tree alternative holds at most 512 MiB of pairs. Count transient arrays and the surrounding application when measuring the actual maximum. Compare the public verification cost, generation time and altered proofs on the same complete requests.

[F1208–F1219](../Akita/BlockScores.lean) cover the weighted terms, marked remainder, shared terminal and adaptive discrepancy. F1218 gives (2n+1)/q if an incorrect total or endpoint must pass the stated continuation. This estimate excludes the rest of the selected-key proof, all openings and the noninteractive challenge derivation. See [the axiom audit](../../bench/akita-opening-chain/results/block-scores/axioms.log).
