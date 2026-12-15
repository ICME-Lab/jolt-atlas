---
id: I0335
from: [I0001, I0266, I0272, I0274, I0286, I0323, I0325, I0326, I0327, I0328, F2314, F2318, F2319, O0126, E02572, E02573, E02575]
keywords: [split gap, virtual quotient, low-bit residue, packed code, row product, zero indicator, quantized attention, Akita]
---

# Can the only early address be two low bits of the score gap?

The [zero-mask obstruction](../observations/O0126-cell-conflicts.md) suggests looking again at representations which work regardless of the fraction of positive outputs. The [direct lookup](I0328-gap-reads.md) eliminates individual addresses at a cost of one late field element for every possible gap in the window. The [interval cover](I0323-fiber-cover.md) puts a complete label in every early address. Consider an intermediate point.

## Low residues, no private mark

Use the [shift rule](I0327-direct-gaps.md) with nonnegative dⱼ, a certified mask for displaced keys, a window B=H V and positive V dividing the fine bin width V W. The integer label at D is e(⌊D/(VW)⌋). Fix m, all data underlying scores, the public shift map and the Akita commitment to short packed low residues rⱼ∈[0,V) before projecting these claims. For a valid packed code the decoding is unique. Extend the decoding arbitrarily off its alphabet for reasoning about invalid proofs. Check the packed code membership even at a zero endpoint coefficient.

    hⱼ=(mᵢ−sⱼ−dⱼ−rⱼ)/V   in the field
    xⱼ=V hⱼ+rⱼ             in the integers after membership
    e(⌊xⱼ/(VW)⌋)=e(⌊hⱼ/W⌋)
    [xⱼ=0]=[hⱼ=0] [rⱼ=0].

Require V nonzero in the field and the high alphabet [0,H) embedded injectively. [F2353–F2355](../Akita/SplitGaps.lean) justify the division, label and field reconstruction. Every honest shifted key has the required decomposition. The direct construction's integer difference bound still uses the full x, before trusting the label.

## High argument first

Use [the same two columns](I0328-gap-reads.md) on the high alphabet, with exponentials and high zeros. The high weight has affine intercept wⱼ and slopes 1, [dⱼ≠0] and uᵢ[rⱼ=0], where u is from the product of row zero counts. Take the auxiliary rows of the high lookup to be singleton occurrences. Bind all cross totals before projection. One late table of H field elements then suffices for this test. [F2357–F2358](../Akita/SplitGaps.lean) recover the displaced-label sum, output and real product endpoint. The projection error in [F2319](../Akita/GapReads.lean) now uses H instead of B. No extra zero counters are submitted per pair or per row.

The high occurrence reduction ends with arbitrary coefficients Aⱼ and Bⱼ on the key and weight. [F2356](../Akita/SplitGaps.lean) leaves two low functions with coefficients −Aⱼ/V on rⱼ and Bⱼ c uᵢ on [rⱼ=0], where c is the last affine slope. The other terms return to the existing score, value, row, mask and shift reads. If a reduction keeps both endpoint claims separate, bind their targets and mix freshly before the low test. Preserve the cost of proving the product of u with any private weight. The public product-tree endpoint coefficients can instead be synthesized by the verifier.

## Low argument second

Pack a consecutive lanes in one signed Akita entry. Use an independent [column projection](I0272-column-lookup.md) on the Vᵃ symbols after the high coefficients are fixed. There are at most 2a columns even with arbitrary lane coefficients. An invalid early code is rejected through this argument regardless of the high transcript. For valid codes the virtual low residues are fixed at the high challenge. No high proof may depend on a later choice of the low decoding. Bind each late vector before its own poles. The earlier high proof, product reduction, occurrence and table reductions, extra claim mixes and Akita errors remain separate.

The ideal payload of raw values for N real cells is N log₂ V + 128 B/V bits with one 128-bit field value per high bin. Account separately for code padding, high and low commitment geometry, low table disclosure, early row data, public shift positions and their classes. This expression is a sizing rule. It does not replace the nonlinear work on N occurrences. The exact model, input arithmetic, availability of a zero tail and observed spread all affect the useful point on this curve.
