---
id: I0445
from: [I0001, I0149, I0266, I0286, I0327, I0338, I0392, I0432, I0433, I0434, I0435, I0436, I0438, O0163, O0166, O0167, O0168, F2948, F2951, F2952, F2953, F2957, F2958, E02768, E03056, E03115, E03145, E03146, E03147]
keywords: [public tokens, causal attention, key pooling, value sums, distant context, prefix difference, multiplicity, representative key, lookup, grouped query attention, Akita]
---

# Can a short attention proof still use every distant value?

The [fixed mask](../observations/O0163-sink-quality.md) lost task quality on the pilot. At [matched complete prompts and responses](I0432-quality-time.md) a different attention rule can use every token and still remove most long-distance score and exponential occurrences. [WeightedKV](https://arxiv.org/abs/2503.01330) merges values at anchors, [SelKV](https://arxiv.org/abs/2607.16213) addresses mass compensation, and [linear residual completion](https://arxiv.org/abs/2604.05438) combines exact and estimated contributions before normalization. Test the following change to integer attention. All token assignments use only the public prefix. They cost no private selection proof under that assumption.

## Causal definition

Keep the [sink and recent slots](I0433-sink-slots.md) with S≥0, W>0 and absolute head-specific positions starting at zero. An older token j≥S first leaves that set at row j+W. At this time assign j to a persistent column c(j) in [0,B). The assignment is fixed for the lifetime of j, may depend on token identity, and must be stable under every continuation of the prefix. At row i let

    Dᵢᵦ = {j≥S : j+W≤i, c(j)=b},
    mᵢᵦ = |Dᵢᵦ|,    vᵢᵦ = Σ_{j∈Dᵢᵦ} Vⱼ,    kᵢᵦ = K_{max Dᵢᵦ}.

Omit empty buckets. Local keys are singletons of weight one. Use the actual rotated representative key with its original position. For one exponent table e, formation of the row maximum or adjacent threshold is over active representatives. With gap xᵢᵦ, the mass term is mᵢᵦ e(xᵢᵦ) and the numerator term is vᵢᵦ e(xᵢᵦ). Sum before any value averaging. Apply the original [odd adjustment](I0434-sink-proof.md) or the [common mass](I0435-common-mass.md) rule once on this expanded row. For common mass, also multiply the predecessor column by m. Apply the diagonal correction only to the actual diagonal. This is precisely the full row with the same score repeated in each bucket (F3032, F3037). All values remain eligible even if their original key is no longer used. Equal logits within a bucket make the change exact. The maximum row length in the integer lift remains the original causal length. Check the spread separately on the resulting trajectory.

## Closing the proof

In the projected lookup of I0434 let aᵢ be a row coefficient, z the output direction, η the mass challenge and u the mask. Use

    μᵢᵦ = mᵢᵦ (u + aᵢη) + aᵢ ⟨z,vᵢᵦ⟩.

Use the same target as I0434. At one missing address the coefficient of u is a positive sum of multiplicities bounded by the original number of visible pairs, below the characteristic. The address check uses only the reduced number of active occurrences. All key, value and output sources, the mask and the population rule must be bound before the challenges. For I0436 replace each individual projected difference by ⟨z,vᵢᵦ−mᵢᵦVᵢ⟩ and apply m to the two mass columns. Do not charge an extra exponential for an empty bucket. Dummy leaves have no actual weight and must have no guard contribution.

Let n(j) be the next appended position in column c(j), or T if none. F3033–F3035 prove that the key lifetime at row i is [j+W,n(j)+W) intersected with [0,T), even when the actual future stop is unknown at inference. At a separable endpoint with row vector x and column factors h, define P(d)=Σ_{i<T, i<d} xᵢ. The two transpose weights on a remote input j are

    key          h_{c(j)} (P(n(j)+W) − P(j+W)),
    value/count  h_{c(j)} (P(T)      − P(j+W)).

F3036 gives both. For the score take x equal to the row factors times Q in each channel. For the numerator include a in the row factors and contract v with z. For mass and guard take the value input as one. A row-only check over active slots needs the interval of each representative, separately from the population weights. Integrate the [physical transpose](I0338-union-terminal.md) across query heads sharing a key. A rectangular head has at most S+W+B columns and these endpoint operations are linear in T at fixed channel count. This does not by itself pay for masks in nonrectangular layouts, the rest of the reduction or Akita openings. Public rule evaluation and the scan over all inputs are required. For private tokens a hidden assignment needs its own proof.

## Can we keep accuracy?

Write pⱼ for the original per-token weight, q for the tied weight, vⱼ for one value projection and y for a center. For a bucket of size m, P=Σ pⱼ and V=Σ vⱼ, F3038 gives

    m Σ (pⱼ−q)(vⱼ−y) = Σ pⱼ(m vⱼ−V) + (P−m q)(V−m y).

The first error is lost correlation within the bucket. The second is the mass error directed toward its mean value. At the tied normalized output y, sum the left discrepancies after dividing each by m and then divide by the original total mass to recover the unrounded output difference. Count local terms as singletons and include any adjustment as weight on the diagonal. Use the two actual integer tables and shifts. Recompute rounding separately. A low-cost representative can help the second error without fixing the first.

Test lexical grouping, positional grouping, a shorter window with the same maximum slot budget, and an equally short window dropping all remote values. Include a control with additional slots at unchanged recent width. Compare whole trajectories and the original reference. The other layers of a hybrid recurrent model have a different state transition. Changing the native Qwen4 selection rule also changes its inference relation. No transfer of quality to a different model follows.

[Lean statements](../Akita/RemoteBuckets.lean) and [axiom checks](../../bench/akita-opening-chain/results/remote-buckets/axioms.log) cover the partition, representative, linear identities and algebraic error split. They do not certify a complete protocol, trajectory quality or elapsed proving time.

## Current assessment

The [equal-count experiments](../observations/O0172-remote-buckets.md) favor pausing the native proof for these assignments. Keeping all old values appears useful against dropping them at the same recent width. The gain largely disappears when the additional keys are spent on recency. The bounded hashes lose more quality than a simple window with the same peak width. A different public feature that predicts both key mass and correlated value content might change this conclusion. Compare any such feature with a matched recent window and include padded domains. The lifetime algebra can also support a growing recent window when its left edge is nondecreasing.
