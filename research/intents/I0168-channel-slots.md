---
id: I0168
from: [I0001, I0053, I0111, I0147, I0148, I0150, I0157, I0159, I0160, I0161, I0166, I0167, F0066, F0670, F0671, F0693, F0767, F0772, F0784, F0792, F0794, F0807, F0889, O0005, O0007, O0012, O0021, O0030, O0031]
keywords: [sparse high words, channel sparsity, grouped commitment, Akita, residual differences, range lookup, public directory, sumcheck]
---

# Can a public channel directory replace both streams of high words?

[The reader with selected keys](I0166-selected-keys.md) no longer sends their indices. [The table argument](I0167-multiplicities.md) targets the lookup counts. The remaining high-word lists occur in both the residual and attention groups. The [channel distribution](../observations/O0031-channel-slots.md) suggests using a slot for a complete time vector, even if only one row of the vector needs the slot. This permits exact representation without assuming that the upper word is constant in time.

## Starting point

- [LLM.int8() §3.2](https://papers.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=5) and [SmoothQuant §3](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=3) motivate looking for persistent outlier channels. [I0157](I0157-channel-defaults.md) already reordered the lists as a transport codec. Its verifier still restores every original value.
- [Spartan](https://www.microsoft.com/en-us/research/publication/spartan-efficient-and-general-purpose-zksnarks-without-trusted-setup/) treats sparse multilinear evaluations through indexed reads. Here the directory itself is public and fixed before any random query. This permits an ordinary public transpose for all time positions and requires no commitment to a private permutation.
- Use the two readers identified in [I0148](I0148-existing-qa.md) and [I0161](I0161-state-words.md). A range lookup asks for the low word. An arithmetic equation often asks for the full value. The correction is needed at both points. [I0147](I0147-residual-product.md) also requires a bound on changes between residual states.
- Akita accepts [a point for each commitment group](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-types/src/opening_claims.rs#L10-L71). [The existing weight and digit batch](../../bench/akita-opening-chain/research/qwen-fold/columns.rs) already uses this interface. [I0111](I0111-columns.md) shows why a separate group has a cost even when the opening is shared.

## Directory and signed range

The original decomposition is x = l + 65,536 h with signed 16-bit l and |h| ≤ 127. A public bitmap specifies which (plane, channel) pairs get a slot. Fix their order canonically. An absent slot denotes the all-zero vector. An allocated slot may also contain zeros. Exclude the first residual input, pure remainders and other planes where h is required to vanish. Bind the signed slot table, the directory and any table counts before the model challenges. The directory leaks channel activity.

Use the 255-row table 0 through 254 on h+127. For each channel shared between two adjacent residual input planes also look up 127+h′−h. A change involving an omitted vector is already bounded by the absolute test. The [counterexample at magnitude 128](../Akita/Residue.lean) rules out using absolute values alone. Form the difference leaves without a second witness. Pad unused leaves to a fixed table row. Test the histogram total against the full padded length. Before treating the difference as an integer, prove that equality modulo the field cannot turn a bad difference into a good one.

## Reduction

For a slot s write Hₛ(t) for its signed high part. A read of an original plane j with channel weights c and time weights v receives the correction

    65,536 Σ_{s in plane j} c[channel(s)] Σₜ v[t] Hₛ(t).

Absorb every claimed correction along with the reduction in which it occurs. The final range-tree read of differences is another linear form. Route the positive coefficients to the new slots and the negatives to the old slots, retaining the common time vector. Fix all these claims before the independent batching draws. Sumcheck the weighted reads together, then open the high polynomials at their own resulting point. The verifier can factor each public coefficient into a time dot product and a slot dot product. Its work for the directory depends on the number of channels, and its time projections scale with the number of distinct time queries.

Compare independent schedules with using the high group as a precommitted producer in the state batch. Also inspect whether the earlier attention group can share that batch. Measure actual proof cost, including unchanged fixture inputs and lossless transport. A finite-capacity experiment must check both the stored slots and the additional difference slots. It cannot establish an architectural limit for all requests. An explicit larger format or the original public lists remain options if a request exceeds the measured capacity.

## Time before slots

[F0792](../Akita/ChannelCut.lean) applies after exchanging the roles of channel and time. Let aᵢ(s) be the coefficient of slot s for the i-th time vector vᵢ. It includes any random weight. In the first log₂ T rounds, project Pᵢ(t) = Σₛ aᵢ(s) Hₛ(t) and sumcheck the pairs Pᵢ,vᵢ. At the resulting time point r use F0784 and F0794 to revisit each real slot once, obtaining Hₛ(r) and the public coefficient Σᵢ aᵢ(s) vᵢ(r). Finish the remaining ten rounds within each polynomial, then open the vector of these polynomial evaluations. For a 1,024-row request this avoids materializing all 20,971,520 extension-field pairs at the cost of a second visit to the signed table.

Each of the two existing range goals is linear in its own corrections. Send only their two mixed contributions, one before each main sumcheck. After that sumcheck the terminal equations need one value per occupied plane. Include both mixed contributions and all these individual reads in the final random combination. Their target is a linear functional of the high witness fixed before the draws. The range and terminal claims are authenticated even when the same plane was used with different weights.

[ChannelSlots.lean](../Akita/ChannelSlots.lean) proves the signed bound, the difference transpose and the projection and batching identities. Its [axiom report](../../bench/akita-opening-chain/results/channel-slots/axioms.log) covers F0903–F0917. The conditional error argument for a fresh scalar uses F0617. It assumes fixed discrepancies and does not supply an end-to-end noninteractive bound.

## Result

[O0033](../observations/O0033-channel-slots.md) checks the two projections against the public lists, counts the actual on-wire costs and measures the reduction. [The public replay](../../bench/akita-opening-chain/research/causal/README.md#check-committed-high-words) uses the high group as a precommitted producer in the state opening. It retains the separate attention opening.
