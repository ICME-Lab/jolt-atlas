---
id: I0578
from: [I0001, I0053, I0055, I0111, I0230, I0456, I0533, I0535, I0559, I0565, I0567, I0574, I0575, I0576, I0577, F3822, F3823, F3824, F3829, F3857, F3860, F3872, O0245, O0250, O0269, O0275, O0276, O0277, O0278, E04066]
keywords: [Akita, signed width, source decomposition, schedule selection, public correction, grouped commitment, model opening, Qwen3-0.6B]
---

# Which storage changes alter the actual Akita model opening?

[Changing only one weight](../observations/O0278-one-weight.md) affected predictions. An [exact shift](I0577-axis-offsets.md) preserves the same grid. Compare both possibilities with preserving all original weights and choosing a different decomposition. This question concerns the numerical source contract and its downstream effects. It must include setup, opening, reader cost and disclosure before any timing conclusion.

## Deliberately fixed geometry

Keep the same polynomial per block of 1024² words at a point with channel bits first and inner row bits second. Do not combine multiple blocks inside another multilinear axis here. Use three scopes.

- W has 149 blocks including the original padding. This uses the actual [vocabulary claim](I0565-vocabulary-proof.md).
- WD has 373 blocks including 56 O matrices and 84 each for the base and refinement of Down, from the [residual join](I0575-deferred-updates.md).
- WDU has 625 blocks by adding 84 each for Gate, Up base and Up refinement. This asks what a common query after the [virtual FFN](I0456-routed-ffn.md) would cost. It still omits QKV, both earlier trace arguments, the activation lookup and all model-linking work.

## Signed sources and corrections

For b signed bits put H=2^(b−1) and store S=((W+H) mod 2H)−H. For each nonzero k=(W−S)/2H authenticate block, row, channel and k. Use canonical sorted positions and reject zero or duplicate entries. At fixed query weights p,c the correction is 2H Σ kᵢⱼ pᵢ cⱼ by [linearity](../Akita/OneWeight.lean). At any earlier projection of W use its corresponding partial correction. In particular the logical projected W consumed by the application differs from the S that must enter every PCS response. Keep that difference even if an implementation shares a partial scan. The proper control is the same registered logical model including the exception list. An early identity has to bind all parts.

These correction counts permit disclosure of weight information. As a concrete registration price charge one little-endian u32 position including block and one i16 multiplier per exception. A private or compressed representation has a different cost. Use the archived [tile digests](../observations/O0276-deferred-updates.md) and signed low digits. Never round after a partial output when the correction has yet to be applied.

## Decision test

Compare the actual [pinned planner](../../bench/akita-opening-chain/research/sink-proof/README.md) with root opening basis 3 and its default source basis search to the admissible single-source-digit choice when available. Validate the exported catalogs under the full standard policy. Measure both the committed digit count and the recursive witnesses. A short source or a lower estimate in bytes need not mean less work. On a device compare the same requests, logical semantics and verification with new model identities where necessary.

[O0279](../observations/O0279-width-catalog.md) gives the 88 catalog results. The common 373-tile source keeps the same automatic schedule dimensions at 12 and 13. A separate O group can gain one Fold digit from a lossless representation change. The [single digit test](I0579-short-source.md) prices this kind of trade on a complete vocabulary application.
