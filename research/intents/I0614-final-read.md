---
id: I0614
from: [I0001, I0204, I0485, I0563, I0565, I0613, F1354, F3301, F3306, F3802, F3803, F3807, F4167, O0029, O0036, O0316, O0319, E04366, E04367, E04369]
keywords: [Qwen3-0.6B, final direction, vocabulary projection, measured residual, norm, auxiliary query, short left factor, hidden activation, CUDA]
---

# Can the last public hidden row disappear without another reduction?

The [matched measurements](../observations/O0319-row-cost.md) leave 2,048 bytes per prediction on the wire for the final signed direction H. That is 1,572,596 bytes even with the offline transport. The direction already lives in the signed trace. Revisit the [coarse winner](I0485-coarse-winner.md) and [ordered score](I0565-vocabulary-proof.md) reductions.

## Earlier than both score tests

For a fixed positive step s≤2²¹ and registered gain g, put a coarse row C in one new signed trace plane. Align C with the prediction suffix of H and fill the rest with zero. Publish N=Σ C² and D=Σ(gH−sC)². Use 4 and 8 bytes per prediction. Check N≤1024² and D≤(16s)². Derive e as the least nonnegative integer with D≤(es)². Authenticate both norms under the same root and before using their integer consequences. F3803 has a pointwise hypothesis on C. Prove it from the committed width and the modular equality for N first. There is no need to prove which C the author selected. It affects only a sufficient outsider predicate. Leaders and exceptional comparisons still use exact scores.

## One new moment column

Append two independent rows to the directional test matrix. Use its time coordinate at the live prediction position. For tags α, β with the time factor included, add βg²H to the second operand of the existing H moment. One new short-left product supplies C((α+s²β)C−2sβgH). Retain the common share and check both additional terminal factors. No widening of the first operand is needed. Check the implications for the streaming contraction and signed words.

## Two terminal reads

Every coarse projection uses the same final column point q. Sum their randomized time vectors before one read of C. The exact edges have a common time vector and use gq on the last H. Route both reads to the existing signed-stack query. Retire the equality with the public copy. Recheck all draw owners, including the zero-round single target. Bind earlier directions, correction lists, step selection, norm reports and all inactive suffixes. Compare with the factored control under the same single and paired requests. Include a regenerated false coarse row, norm and distance. A successful experiment still has public per-position data and does not establish privacy.
