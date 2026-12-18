---
id: I0765
from: [I0098, I0181, I0186, I0187, I0193, I0438, I0748, I0762, F1159, F4365, F5660, F5665, O0400, O0401, O0409, E05387, E05400]
keywords: [paired causal heads, upper product, finite forest, cut depth, synchronized interpolation, last column, scalar product]
---

# How much can a small forest save while preserving every group product?

A long input supplies G groups of whole head pairs. In each group place the packed query bits first in both the square and the extra column of [I0762](I0762-paired-scatter.md). Their depths are d and c. For each group keep both scalar product roots. This allows a count table to span any contiguous set of whole groups within its capacity, independently of which parts of the proof share work.

## Keep the upper proof small

Choose K=2ᵏ groups at a time. In every real group form square cells of K consecutive leaves each and column cells of two consecutive leaves. Complete any missing group with ones. Each upper heap then has depth d or c−1+k. For each heap send the real roots, extend publicly with ones, and draw k coordinates to start a walk from these K roots. At an upper terminal split off the high k group bits. Recover the low scalar claim of each real group by opening a sibling pair at the suffix of the low point, interpolate at the low first coordinate and compare their weighted sum, including empty groups, with the upper terminal. Authenticate each such sibling pair by descending k more square layers or one more column layer.

The reader can check each sibling component separately using the upper pair before interpolation. In this form the group check is independent of the first low coordinate. Preserve the two components until after verification. At every layer the next first curvature is committed before drawing the new first challenge. A previously chosen value cannot be reused as this fresh challenge.

## Share the query point

At the final layer submit both first curvatures before one draw. For subsequent common rounds submit both pairs of coefficients before the next common draw. The column runs out of parent variables first. Save its two final siblings while the square completes its remaining coordinates. Fix both terminal sibling pairs before drawing the final common low bit. The terminal points have the same first c coordinates. In particular the same query point works for every head pair in the group. No independent column rank is needed in the five query and three key columns of I0762. The two simultaneous checks at a common draw still require an appropriate error bound.

## Count messages before comparison

A scalar layer at parent dimension i uses 2i+1 fields. The two upper walks in one forest therefore cost d²−k²+(c−1+k)²−k² fields in addition to the roots. A real group contributes two roots, four seam fields and k(2d−k)+2c−1 lower fields. An independent square and column use d²+c²+2 fields instead. With G=144, d=28 and c=15, k=4 gives 714864 bytes including a digest and nonce. The independent control costs 2329392 bytes with this header. Execute both on the H100. Report the cost of regeneration and compare the complete causal rows with the old sample. Keep off-wire references separate. This diagnostic alone has no authenticated input or inference claim.
