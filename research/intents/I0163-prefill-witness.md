---
id: I0163
from: [I0001, I0084, I0124, I0125, I0127, I0141, I0148, I0149, I0150, I0153, I0161, F0479, F0483, F0484, F0485, F0655, F0659, F0687, F0688, F0698, F0699, F0700, F0704, O0014, O0017, O0024, O0025]
keywords: [causal attention, fused witness generation, prefill, trace generation, FlashProve, Metal, tied maximum, mirrored gap, rounding slack, memory lifetime]
---

# Can the prefill produce the exact attention witness during the original forward pass?

[FlashProve's attention forward code](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/attn/forward.cuh#L157-L172) returns a maximum, the first index attaining it, a denominator, rounded values, remainders and lookup data. See the [exact score and division kernels](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/attn/forward_kernels.cuh) and [§11.3](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md#L304-L349). The [Q10 implementation](I0125-exact-attention.md) already uses the row-local computation of [FlashAttention](https://arxiv.org/abs/2205.14135) with exact integer scores. It returns only the rounded output to the tracer. For a grouped proof the host then repeats normalization, rotation, causal scoring and weighted averaging to produce [the shared table](I0150-shared-attention.md).

Use a known prompt and response with P+R−1 causal rows and prove all R predictions as before. During the trace, generate the attention planes directly from the four QKV tiles. Return the exact rounded output to the model, keeping each stage's committed low words and the auxiliary data used by the range and fraction trees. Draw no premature challenges. Freeze the same side file and public commitments at the same protocol locations.

## Direct writing of a rectangular witness

For height T=2m, a real query i uses keys 0 through i. Select the first maximizing p. The low rows i<m write gap d(i,j) at (i,j). The high rows i≥m write d(i,swap(i,p,j)) for j<i at (T−1−i,T−1−j). They omit exactly the winner after this exchange. The diagonal of each high row has no destination. These writes partition the rectangle by F0687 and F0688. The side retains the original index p, including ties. Initializing unwritten slots to zero handles partial heights. Each gap must fit an unsigned 32-bit word before separating it into its 16-bit quotient and remainder.

Write H = 2N+Z−2Zo and J = 2Z−1−H for the same numerator N, denominator Z and rounded output o that the model uses. Reject if either exceeds the existing 16-bit limit. Use the same floor on negative inputs. These words, gaps and selected indices are needed by the prover. Only the previous public fields may cross the wire.

## Charge the earlier lifetimes

At height 1,024 one layer has 8,388,608 gap words and 2,097,152 pairs of slacks. The GPU must not store an extra full square of scores. Include capture, host copies, histogram collection and the longer live interval through the vocabulary head and digit commitment in the end-to-end comparison. The original bridge bytes can disappear for QKV during this path. Keep independent replay on existing raw inputs. Compare all 16 files and inspect signed extrema, equal winners, overflow failures and the padded layouts.

## Result

[PrefillWitness](../Akita/PrefillWitness.lean) checks the access pattern, ties, signed division and the two packed words. The [implementation and reproduction steps](../../bench/akita-opening-chain/research/causal/README.md#capture-the-exact-attention-records-during-prefill) include the device tests and paired whole-process checks. [O0027](../observations/O0027-prefill-witness.md) reports the earlier live set, shorter combined pass and the change of peak interval. The raw proof and public statement stay fixed.
