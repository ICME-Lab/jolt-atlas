---
id: I0264
from: [I0001, I0144, I0149, I0150, I0163, I0166, I0183, I0193, I0216, I0262, I0263, O0030, O0108, E02156, E02158, E02159]
keywords: [Maverick, Qwen3-0.6B, causal attention, triangular packing, private maximum address, saturated exponential, virtual slacks, shared Akita opening]
---

# How much of the Q10 attention proof already applies to Maverick?

The surviving arithmetic gap after [the signed norm experiment](I0263-norm-sums.md) is the causal attention rule. Reuse the general Q10 identities before introducing a new representation. For the measured [integer procedure](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#6-attention) there are 40 query heads in eight groups of five, 128 channels and 1,024 positions. Use the actual sh=7 of each layer. No Q/K head normalization is called in this procedure.

## What changes and what survives

| Q10 result | What to retain | What needs checking here |
|---|---|---|
| [F0687–F0696](../Akita/Readback.lean) | Map the inclusive low triangle and strict high triangle to one rectangle. Transpose a read by two scans. | Pair consecutive query heads inside a 2²⁰ plane. The time point changes meaning for the slacks. |
| [F0698–F0705](../Akita/Winner.lean) | Exchange the selected high-row key and its diagonal, omit the selected key, add its known contribution and use the two slack coefficients. | EX[0] is 4096. Any attained maximum works, including the diagonal. |
| [F0857–F0870](../Akita/SelectedKeys.lean) | Six scatters on a common key axis and one address polynomial for all K and V corrections. | One spare plane at index 193 is enough for the 40 ten-bit addresses per time, with column 64·bit + head and zero extensions to 64 heads. Authenticate those bits and check the causal predicate. |
| [F1209–F1216](../Akita/BlockScores.lean) | A quadratic reduction over channel, time and head with one pair of endpoints. | Use 64 head indices and zero extension. Reorder the five query pieces and the eight shared KV heads explicitly. |
| [F0648–F0649](../Akita/Quotient.lean) | The integer rounding iff and the modular lift of the two virtual slacks. | The bound parameter can be 65536. Check high bytes for radix 32768, both low residues, Z, the numerator and o. |
| [Two-point products](I0216-two-points.md) | Commit the witness and counts before the two poles. Interpolate the correction at the last level. | Only pairs 0 through 27 have two active roles. Use the already implemented binary count descent. |
| [Weighted bins](I0172-late-residues.md) | Use a single scalar to read the value and output. | A second, adaptive fraction proof is avoidable if the exponential is small enough to bind with the residual in the typed lookup. |

Read [the Q10 coefficient implementation](../../bench/akita-opening-chain/research/qwen-fold/qa_reads.rs) and [its address continuation](../../bench/akita-opening-chain/research/qwen-fold/qa_selected.inc) as the controls. Recheck the linear maps on both group sizes. Do not specialize or recertify valid identities solely because the tensor has more heads.

## New finite relation

For a causal query i choose a position p≤i and set D=score(i,p)−score(i,j). [FlashProve](https://assets.claude.com/a492b1fea80e6dcfe4e908ed77bd44961f8c02c2.pdf#page=12) exploits the rounded zero tail. The [reference format](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md#the-calls-tables-keys-and-lengths) carries a width flag. Here store just r and e. Use one lookup of (start,D−r,e) and one of (rest,r,e). Use 16-wide starts through EX[2306], then 32768-wide starts from D=295296. Move the last start back 127 to 1072660737 so its inclusive endpoint is exactly 256·2047². The last two intervals overlap with zero weight. The 966 positive values share 966·16 remainder rows. Large residuals require a zero weight. Check both directions, particularly negative differences, the upper endpoint and the point at which a wrong width would resurrect the exponential.

For output o with numerator N and denominator Z put H=2N+Z−2Zo and J=2Z−1−H. Store the two high bytes. Use one byte type for both high words and reuse the zero-weight residual type for both low words. The bytes add 256 rows to the 99,407 start and residual rows. Thus 20 start, 20 residual, 10 high and 10 low roles fill 60 of the 64 addresses. Account for the remaining identity leaves.

## Proposed reduction

Reuse the [two-axis mirror](I0149-causal-reads.md) with s≤r mapped to (r,s), and s>r mapped to (1023−r,1023−s) before the [transposition](I0150-shared-attention.md). Write C for the rectangle coefficients at the fourth product endpoint. In the score term weight each head by its start coefficient and prove a sum of Q times the centered C-read of K. The two slack coefficients α and β at the same product point give λ=2(α−β) and ρ=α+β. The slack sum equals

    Σ E(i,j) · [λ(i) (V(j,b) − o(i,b)) + ρ(i)] − Σ β(i)

with b the seven channel coordinates of that point. Prove the stored rectangle dot product separately and include the omitted maxima with coefficient 4096. Bind these totals before any reduction. Two quadratic reads now leave Q, a centered key term, E and the linear bracket. Use fresh weights on the query, centered key, bracket and missing term.

Collapse the ordinary scans by the [transpose](../Akita/Readback.lean). The two selected terms have the form of F0858. Combine both with the direct reads on the key and head cube. Take the two three-way scatter products with the public reversed columns. The key endpoint leaves four reads of Q, o, K, V. Reduce the remaining scalar over queries and heads by [the existing address rule](I0166-selected-keys.md) with bitness and order. Use the low-to-high comparison recurrence and enforce zero addresses for padded heads. The degree is at most 12. The query endpoint leaves two K,V reads and ten selector bits. Charge every one of these reads, the exponential endpoint, the two typed leaves and the counts to the original linear trace reduction. Keep all point changes explicit. An interpolated product is generally different from the product of the interpolations.

## Scheduling and alternatives

Try 282 planes per slot and 423 polynomials. Cutting the first reduction into panels and restoring its source follows [the Q10 checkpoint work](I0199-short-rebuild.md). Test whether waiting for the outstanding opening before loading a routed layer is necessary. [One grouped opening](I0171-one-root.md) remains interesting after the arithmetic proof is connected. Retaining all 48 signed sources for a single challenge would exceed the current device and host capacities. Estimate the cost of replay, spilling or changing the response boundary before adopting that grouping.

The test concerns the measured batch. It does not establish an overall error probability, hiding, minimality of the opening schedule or proof of any other integer specification.
