---
id: I0190
from: [I0001, I0157, I0160, I0168, I0170, I0171, I0174, I0176, I0183, I0185, I0186, I0187, I0189, F0784, F0792, F0794, F0906, F0907, F0910, F0913, F0920, F1093, F1101, O0031, O0040, O0044, O0045, O0047]
keywords: [Qwen3-0.6B, hierarchical bitmap, time window, signed high words, Akita, slot capacity, range proof, public support]
---

# Does the quarter-window reduction improve a complete independent proof?

[O0047](../observations/O0047-slot-windows.md) gives the occupied positions. A reversible transport of the original bitmap could already save most of its bytes. [SMASH](https://arxiv.org/abs/1910.10776) and its [public implementation](https://github.com/CMU-SAFARI/SMASH) use a hierarchy of bitmaps to represent sparse matrices. Test the cost of changing the algebraic unit of a high correction while accounting separately for the bytes saved by the hierarchy.

## What changes in the opening

For each nonzero byte in the existing mask, keep its eight bits and set one bit in a coarser mask, repeated three times. Send the final coarse mask and the three sets of present bytes from coarse to fine. Check unused bits and require each indicated byte to be nonzero. For each present ordinary channel in canonical order send four bits, low window first, with at least one bit set. Require zero in any spare nibble. Exclude the existing carry flags from this last count. Bind the input, layout identifiers, directories, histogram and commitments before the proof's first random point.

In each plane order the active subslots first by channel and then by window. An ordinary entry in original position t and channel c is now in lane t mod L of the slot at the rank of (c,⌊t/L⌋), with L = T/4. Only equal windows across adjacent residual inputs need a difference. Scale digits and the two carry digits per marked tile use four consecutive subslots each. The signed test covers regular and carry subslots plus the virtual differences. Exclude scale digits as in [I0170](I0170-reciprocals.md).

The verifier reconstructs all addresses. For each existing read split the original time coefficients into four consecutive parts. Route every ordinary channel coefficient to the parts that exist. A full carry or scale coefficient goes to each of its four slots. Apply the signed adjoint to the new difference list before mixing the old claims. This is local to the high group. Leave the full time vectors unchanged in the inference and state equations. Use log₂ L time rounds and then twelve slot rounds, preserving the total number and the final polynomial order. Check the number of scalar multiplications and data movement for the longer list of slot coefficients.

## Comparisons and limits

Use 4, 6 and 12 polynomials and range depths 19, 21 and 24 for heights 64, 256 and 1,024. Compare the [old cut](I0186-cut-forest.md) with four and six groups in the last opening. Check schedule geometry against [O0040](../observations/O0040-aligned-openings.md). Register each layout independently of the prover. Compare the serialized sizes with a reversible hierarchy applied to old proofs, verify restored packets and price the newly planned Akita catalog, public material and compressed transport.

The support is public. Four-way support exposes more about time. A valid proof does not require a minimal mask. A denser request or a larger set of carry tiles can fail capacity. Keep the old layouts available and distinguish failure to encode a witness from evidence of an incorrect inference. These sizes describe an experiment and do not bound all model inputs.
