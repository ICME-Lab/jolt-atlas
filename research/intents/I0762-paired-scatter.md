---
id: I0762
from: [I0098, I0181, I0187, I0368, I0438, I0736, I0746, I0748, I0753, I0755, I0758, I0761, F2540, F2541, F2543, F2983, F2984, F5598, F5600, F5654, F5656, O0396, O0400, O0407, E05380, E05381, E05382, E05383]
keywords: [paired heads, orientation, full row, causal scatter, tuple product, long context, virtual labels, future records]
---

# Can one dense product certify a whole sparse head without a sparse time comparison?

The eight levels of [rectangles](I0755-grouped-labels.md) split a row into several possible address ranges. They also leave dense bottom triangles. Revisit the T by T+1 rectangle of [I0438](I0438-exact-strips.md) for two full heads. With packed row i and column c, let H denote head zero on c≤i and L denote head one otherwise.

| Head | Packed row | Packed column | Ordinary causal rule |
|---|---:|---:|---|
| H | t | k | c≤i |
| L | T−1−t | T−k | c>i |

Every address on the ordinary T by T square of a head has a unique packed location for that head, even above the causal diagonal. Every packed location has exactly one causal preimage across the two heads. At the two outer columns one of the unused preimages is outside the square. Its aggregate is zero.

## Account for both possible contributions

Let eH,fH,eL,fL be the sums of the two kinds of label at the two preimages. As in [I0761](I0761-tile-tags.md), ignore out-of-domain addresses and records crossing heads. Keep a distinct sum for each orientation. Freeze the same base-field arrays before testing the dense product. On the dense side take the genuine gap g at the unique causal preimage, and o=0 for H or 1 for L. Independently draw z,r,s in the quadratic extension with basis u. Use the ordinary product of

    z − (g + u eH) − r (fH + u eL) − s (fL + u o).

For each allowed key and orientation the dictionary assigns both true labels to the appropriate side and two zeros to the other side. Prove the counts and products against the actual dictionary. The three coefficients encode six base entries injectively. In particular an arbitrary field gap cannot impersonate a different orientation by a shift. [I0368](../Akita/TupleClasses.lean) charges one unit of total degree per site. With honest records only the two nonzero labels of a site need be generated.

If the encoded multisets agree, each true time pair sees its two correct aggregate labels. A future pair sees two zeros in its own orientation, even if the other preimage has large weights. This suffices for all further linear contractions. A check of a nonlinear function of individual records would need its own justification. The orientation term at a dense terminal is a public weighted strict triangle. The authentic gap point still requires a causal QK reduction.

## Combining the terminals

Place packed row bits first. For each pair with a shared low point, its row factor X depends on the query and the column factor Y on the key including the high pair index. At H the label part is X Y (u e+r f). At L it is X Y (r u e+s f). Thus use query functions Xe and Xf equal to X times the two coefficients chosen by the query head. Include C for the predecessor check, A for the additive row check and B for the centered value check. As before multiply each query and key entry by its complementary head tag. The query columns and weights are

    (A,C,B,Xe,Xf)       (e ΣL, f ΣL, e ΣV, e ΣY, f ΣY).

Here L in a sum denotes the tagged constant on the key dictionary. With query challenge a and terminal weight θ, the key columns (L,V,Y) have weights θ times

    (e+a f, a² e, a³(e+a f)).

For key challenge b, the terminal coefficient is (1+b²a³)(e+a f)+b a² e, multiplied by the joint point weights. The whole reduction uses degrees 8 and 4. This is a projection of the true labels of each head, valid for either parity. Authenticate both time axes, the head masks and the public coefficients. An extra terminal point on a split pair needs an extra rank term or separate proof.

## Costs to compare

There are T entries per head per address dictionary, independent of the number of levels. At eight levels the disjoint rectangle plan uses 4T entries per head per side before bottom triangles. An honest list may combine runs across the former level boundaries. The count dictionary doubles from one orientation to two, with no extra slot in the site product. The public orientation mask can use two-state prefix arithmetic. Costs still include the product over every causal site, two address tests, count binding and evaluation, the cut argument, the actual Akita openings and regeneration of site operands. Measure these separately. Reordering projected rows after the draw or sending dense references to the verifier would change the question.
