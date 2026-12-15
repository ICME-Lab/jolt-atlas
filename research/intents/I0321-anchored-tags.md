---
id: I0321
from: [I0001, I0144, I0216, I0266, I0272, I0287, I0291, I0293, F0049, F1472, F1972, O0111, O0124, E02522, E02523, E02524, E02525, E02526]
keywords: [attained maximum, deterministic tag, variable width, interval lookup, signed gap, marked zero, quadratic extension, multiplicity]
---

# Can the mark itself authenticate variable residual widths?

In [the tiled plateau construction](I0291-tiled-plateau.md) an unchecked window could turn a fine exponential into zero. Consider a code giving a start a, a type t, a label and an indicator of the distinguished mark. For each ordinary type t the public residual set Rₜ defines which gaps a+r are permitted. Require the label to be exact throughout that set. The largest type M is a mark with a=0, Rₘ={0} and the correct label at zero. Allow an ordinary zero for ties.

At each live cell use the field key

    m − s − a + κt,

with actual integer score s and arbitrary field row reference m. Check the multiset against public keys r+κu with r∈Rᵤ and fixed integer multiplicities, including one copy of κM per live row in total. Separately check exactly one decoded mark per row, for instance by a projection with fresh row weights. The marked index may stay hidden. A code can be fixed by a short tuple address under Akita. Its later linear reads need an indexed argument.

## Why the row reference can be arbitrary

For each matched residual put x=a+r and δ=u−t. Then m=s+x+κδ. Compare any cell with the marked position of its own row. Assume κj+b=0 implies j=b=0 for integer |j|≤2M and |b|≤B, where B covers the score spread plus absolute reconstructed offsets of both cells even before the type is known. This forces δ to be constant within the row and s+x equal as integers.

The marked input has t=M, so the common translation is nonpositive. Every output mark must therefore come from an input mark. There are at least as many output marks as input marks. All marks survive and every row translation vanishes, including in singleton rows. The matched residual is of the requested type everywhere. At the marker x=0 fixes m to the actual marked score. If every valid x is nonnegative this score is the maximum. The proof does not read an integer representative of the initial m.

Without the global multiplicity, a row containing a marker and an ordinary neighbor can use h ordinary types 0 through h−1 and marker 2h−1. The marker-to-ordinary differences then exceed all ordinary differences. This diameter is minimal for disjoint difference sets with the marker above all ordinary integers. Global multiplicity lets the marker move down to h. For example tags 1 and 2 translate to 0 and 1 under a shift by −1 if the count is unchecked.

## Choice of κ

A non-base extension coordinate works when 2M and B are below the characteristic. An ordinary integer K>B works if 2MK+B is below the characteristic. For the Akita prime take K=2⁵⁵, M≤255 and B≤2⁵⁴+2³¹. Check the pre-decoding spread in each application. Both encodings use fixed keys before drawing the two poles, so the [public correction for the final product](I0216-two-points.md) remains available.

[Theorems F2277–F2284](../Akita/AnchoredTags.lean) and [axiom checks](../../bench/akita-opening-chain/results/anchored-tags/axioms.log) cover separation, the common translation, the count implication, integer recovery and the local diameter. The matching witnesses, the row marks and the code-to-label relationship are premises. A product check must justify the matching witnesses and a separate argument must bind the decoded inputs.
