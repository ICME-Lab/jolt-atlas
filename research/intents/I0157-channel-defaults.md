---
id: I0157
from: [I0001, I0053, I0117, I0143, I0146, I0147, I0150, I0155, I0156, F0069, F0407, F0669, F0670, O0005, O0007, O0012, O0015, O0019]
keywords: [sparse correction, high limb, outlier channels, strict majority, sparse dictionary coding, linear projection, lossless compression]
---

# Can persistent outlier channels reduce exact correction reads and their transport?

[O0005](../observations/O0005-high.md), [O0007](../observations/O0007-high-difference.md) and [O0012](../observations/O0012-qa-range.md) show why a clamp would change values or fail the signed update bounds. After [O0019](../observations/O0019-embedding-transport.md), the correction lists are among the remaining public values that scale with context length. The existing [residual](../../bench/akita-opening-chain/research/qwen-fold/residual.rs) and [attention](../../bench/akita-opening-chain/research/qwen-fold/qa_reads.rs) readers each evaluate the corrections at two separable points.

[LLM.int8() §3.2](https://papers.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=5) isolates outlier dimensions. [SmoothQuant §3](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=3) reports that the magnitudes of specific channels are consistently large. This gives a reason to group by channel. It does not imply a constant signed upper word. [AWARE](https://mboehm7.github.io/resources/sigmod2023a.pdf#page=4) uses sparse dictionary coding and reference tuples. Apply those ideas to the exact integer high part that the Akita proof already discloses. Reuse [F0069](../Akita/Sparse.lean) to group equal coefficients, [I0117](I0117-low-projection.md) for early contraction and [I0143](I0143-traffic.md) for a matched transport control.

## Preserve adjacent-state bounds

For one plane and channel, write hᵢ for its signed upper word at padded position i. It is in [−127,127]. Use a nonzero default d only when more than half the positions share that exact integer. Use zero otherwise. Transmit the actual value of each exception, including zero if needed. The difference hᵢ−d can require nine signed bits. Reconstruct it in wider arithmetic. An omitted channel represents all zeros.

For consecutive residual states with defaults d and e, check |e−d|≤127 and the actual high differences on the union of exceptions. This suffices everywhere. For necessity, if either default is zero, its comparison always passes. Otherwise the two strict majorities intersect, so the comparison occurs at an actual position. With non-strict majorities the test could reject a valid update. Apply [F0670](../Akita/Residue.lean) with the exact low words. Include the padded positions and the prescribed zero high part of the input embedding.

## Evaluate a column only once per read

For weights uᵢ on positions and v on this channel the contribution to a correction read is

    65536 v (d Σᵢ uᵢ + Σ_{a≠d} (a−d) Σ_{i:hᵢ=a} uᵢ).

The sum over positions is one for a complete equality vector. The formula also works with zeroed rows if the actual sum is used. A strict majority decreases the number of explicit rows even after counting the default. Count classes separately from rows. The bound on rows alone gives no bound on dictionary overhead, parsing time or memory traffic for gathering u. There is no new arithmetic claim to commit.

## Comparison

Use the original sparse list as the control. Measure the contribution of channel order separately from any majority effect. Compare raw and shuffled Zstandard sizes on the entire packet. Include all table headers and preserve the exact byte sequence consumed by the existing verifier after decoding. Keep the winner indices, labels, histogram checks and every opening. A transport experiment does not eliminate disclosure. Count the cost of constructing the representation, restoring it and evaluating later reads separately.

## Result

[ChannelDefaults.lean](../Akita/ChannelDefaults.lean) proves the exact integer test, its counterexample at a tie and the grouped read using F0069. [O0021](../observations/O0021-channel-defaults.md) separates the effect of grouping from choosing the majority. The latter saves explicit visits on long requests but accounts for a small share of the transmission saving. The [test procedure](../../bench/akita-opening-chain/research/causal/README.md#measure-channel-grouping-on-verified-packets) checks the original bytes before and after each round trip.
