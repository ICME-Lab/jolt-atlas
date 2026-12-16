---
id: I0507
from: [I0001, I0130, I0147, I0161, I0162, I0170, I0192, I0219, I0491, I0503, I0504, I0505, F0534, F0808, F0945, F1487, F3406, F3407, F3408, O0216, O0217, E03572, E03573, E03577, E03578, E03581]
keywords: [late scalar claim, disjoint blocks, affine offset, sumcheck, low channel, projection, transcript order, signed response]
---

# Can a short response join the existing residual sumcheck after the expensive rounds?

The [block filter](I0504-block-filter.md) answers a matrix with rows i and m=2ᵈ lanes j. The [existing channel loop](../../bench/akita-opening-chain/research/qwen-fold/residual.rs) already folds both X and Y over the same ten channel coordinates before the time rounds. To avoid folding a new dense weight at each original site, take contiguous blocks of m channels and join the extra claim after the first d channel rounds. Stage, source tag, time and the remaining high bits all belong to i. Require the order of lane coordinates in the response to match the circuit, including padding.

## Chronology and algebra

1. Bind the source R over the base field, including the public layout and corrections. An arbitrary checkpoint selected only after support is drawn does not qualify. Fix which branches are exact fallbacks and charge every valid transcript.
2. For each row draw a uniform independent support fᵢ among M choices with signed coefficients Cᵢ(fᵢ,u). Bind every signed integer answer Zᵤⱼ in [−K,K] before revealing the first d channel coordinates r. A failed length or magnitude check rejects this branch. In the counting argument extend the response by a dummy short vector on aborts.
3. Complete the existing low rounds. At r, let MLE denote the multilinear evaluation on the Boolean lanes. Draw a fresh uniform field element wᵤ independently for every slot. Add the following new claim to the existing scalar at this point.

       Σᵤ wᵤ MLE(Zᵤ,r) = Σᵢ Wᵢ MLE(Rᵢ,r),    Wᵢ = Σᵤ wᵤ Cᵢ(fᵢ,u).

   If R=X−H with H the public correction in state units, move Σᵢ WᵢMLE(Hᵢ,r) to the left with a plus sign. Apply the same rule to Y in its actual units. Continue the common sumcheck with one weight times the existing folded source for each affected row. The degree of these added terms is at most two on each remaining axis. The verifier must evaluate those public weights at the final point and check the same authenticated wire, including every transition to an Akita opening.

## Conditional loss

Fix prior coins and a fixed R with a residue outside the signed radius 2K. The support under which an exact short response exists costs at most 1/M. Outside that set, some response row has a nonzero error vector Eᵤ. It is fixed before r. Its folded error vanishes with probability at most d/Q in a field of cardinality Q. If it survives, cancellation against the previous running discrepancy a(r) requires

    a(r) + Σᵤ wᵤ MLE(Eᵤ,r) = 0.

This costs at most 1/Q even for a discrepancy chosen as a function of the supports and r. When the response is exact, the old discrepancy is unchanged pointwise. The slot weights themselves randomize the join. The [formal result](../Akita/ChannelJoin.lean) gives 1/M+(d+1)/Q for the stated bad-source experiment. See [axioms](../../bench/akita-opening-chain/results/channel-join/axioms.log). Treat a false prior claim with its own low-round soundness bound. For a false response on a good source use the conditional collision bound alone.

The [width-128 measurement](../observations/O0216-block-filter.md) sets d=7, so the conditional term is 8/Q. The [sparse energy guard](../observations/O0217-energy-guard.md) still needs to authenticate the marked low words. A separate random projection on the fixed marked set can also use those wires, with its own loss. No claim here shortens the commitment or authorizes replacing independent support by a small random seed without an additional argument.
