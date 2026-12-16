---
id: I0506
from: [I0001, I0338, I0432, I0433, I0435, I0436, I0438, I0445, I0464, I0502, F2951, F2953, F2957, F2958, F2959, F2961, F2966, F2983, F2985, F2988, F3033, F3034, F3035, F3036, F3038, F3397, O0163, O0164, O0165, O0168, O0170, O0172, O0184, O0213, E03018, E03099, E03171, E03175, E03484, E03568, E03569, E03570, E03571]
keywords: [causal attention, arbitrary eviction, public prompt, replacement, equal budget, linear transpose, total variation, common mass, token priority]
---

# At fixed attention cost, which old keys should a public policy preserve?

The [common-mass comparison](../observations/O0213-quality-confirm.md) favors full visibility over the 32+96 window. Public [remote buckets](../observations/O0172-remote-buckets.md) did little against simple recency at identical slot counts. Reconsider the choice using information that is already part of the inference statement. The prompt boundary is known at prefill. Each recent token can also have a public priority. Avoid score-dependent selection in this experiment.

## Exact layout with arbitrary replacements

Fix B>0 from public inputs before response generation. Give positions 0 through B−1 their own columns in order, then put each new key j into any one lane c(j)<B, irrevocably evicting its previous occupant. Require c(j) to use only information available by j. Let e(j) be the first later arrival in that lane or T at the end. For every i<T, a key j is visible exactly on j≤i<e(j). This is the latest arrival in the lane at that prefix, so changing future arrivals cannot change the mask for earlier positions. There are exactly min(B,i+1) active keys.

For a row direction x and column factors v, the transpose at key j is

    v_{c(j)} (P(e(j))−P(j)),      P(a) = Σ_{i<a} xᵢ.

This holds for every linear read and in particular for both K and V. The [older representative rule](I0445-remote-buckets.md) distinguished the lifetimes of keys and values. Here they coincide. For K use the row direction times each query channel. Sum contributions on shared physical heads. A forward scan updates a column-weighted sum by removing and adding one term at each replacement.

For a pair of heads use the [exact strips](I0438-exact-strips.md) on the initial length u=min(B,T) and two width-B tails. The active area is u(u+1)+2B(T−u). Strip axes can be narrower than a row. At the start of each tail strip, initialize its columns with their live occupants, obtainable from the public lane log. Then update only columns in that interval. The head pairing, strip boundaries and tail slack can all be identical across policies with the same B. Policy computation, finding initial occupants and the actual field arithmetic still have costs.

## Changing a row in the common-mass rule

At the same scores keep the diagonal and any subset of keys. Under [K=1](I0435-common-mass.md) the retained sum at the original center is still at most R. Hence its first passing center cannot increase and every retained uncorrected weight is nondecreasing. Let L be the deleted mass. Let G be the total increase of the retained off-diagonal weights. The corrected diagonal changes by L−G. With d the original anchor correction, nonnegative new correction implies G≤L+d. Thus the total variation between the normalized integer weight rows is

    (L + G + |L−G|)/(2R) = max(L,G)/R ≤ (L+d)/R.

When the retained predecessor already exceeds R at the old center, that center is unchanged. In this case G=0 and a deletion of zero weights is exact. A small deletion count can still have large mass. The local formula does not assume that later layers see unchanged scores.

[F3415–F3420](../Akita/PublicLanes.lean) and [axiom checks](../../bench/akita-opening-chain/results/public-lanes/axioms.log) cover the prefix condition, counts, transpose and integer mass identities. Hidden histories, choices based on private activations, or reintroducing previously evicted keys require additional work.

## Equal-capacity experiment

On the fixed [complete responses](../observations/O0170-swiglu-quality.md) let P be the prompt length, here at least 52. Take B=P+W. Preserve the initial 32 and W most recent keys. On overflow consider the P−32 older survivors and the key that just left the recent group. Evict their minimum under a public priority, breaking ties toward keeping newer keys. By induction the remaining P−32 are the highest priorities among all expired non-sink keys. At the first overflow this follows by selecting from the full initial set. On each later step a discarded key already had P−32 higher-priority predecessors, all still in the candidate history. A fixed priority can never promote it back.

Try recency, prompt membership, an ASCII digit and an ASCII digit within the prompt. With the prompt priority keep every prompt token. With recency the suffix has width B−32. Include every prediction, preserve full visibility on the other heads and use the original base-model logits. The two [quality and time requirements](I0432-quality-time.md) remain separate.

[The matched comparison](../observations/O0228-public-lanes.md) finds no clear KL gain from preserving the whole prompt in place of recency. All tested policies still change dozens of margin-one decisions. Keep the transpose and mass variation identities. Reopen replacement when a priority predicts useful lost mass at the same cost on a separate sample, or when the retained geometry itself reduces measured proof work.
