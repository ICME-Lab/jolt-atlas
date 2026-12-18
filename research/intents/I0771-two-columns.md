---
id: I0771
from: [I0436, I0611, I0753, I0754, I0761, I0762, I0767, I0770, F4135, F5600, F5654, F5658, F5663, F5664, F5732, F5734, F5737, F5739, O0414, E05447, E05448, E05449]
keywords: [anchor, centered value, current mass, type tags, complementary exponents, joint address, two columns, sparse corrections]
---

# Can both axes use only two columns?

Use [the anchored representation](I0770-anchored-correction.md) at a key a common to every causal query of one head, usually key zero. Keep C=2M+1. Eliminate twice the current weight E at the anchor. For two unrestricted base-field scatters d,t put

    Eₖ = 2dₖ + [k=a](C−Σⱼ(2dⱼ+tⱼ)).

The relation for a genuine gap fixes E=2e and permits t=0, t=2(f−e) and odd t between them. Future pairs of that orientation must have E=t=0. Authenticate all these tuples before using the odd total. Every valid row has a preimage with dₐ=0 and dₖ=eₖ elsewhere.

## Move the origin of both linear functions

Pack the extension coordinates as (gap,orientation), (E_H,E_L), (t_H,t_L). Take fresh slopes r and 2s in the extension field, of odd characteristic. The orientation multiplier J is 1 on H and the basis vector u on L. For a factored terminal X Y, the label part of the dense projection is J X Σₖ Yₖ (r Eₖ+2s tₖ). Keep the public marker, true gap projection and product checks. The doubled value target on a row is

    2M B Vdiag + B Σₖ Eₖ(Vₖ−Vdiag),

where B is the value test coefficient. Combine the two tests and extract the row constant

    B (C Vₐ−Vdiag) + C r J X Yₐ.

The remainder is a sum of the following terms, with L the constant one on valid keys.

| Type | Weight | Query columns | Key columns |
|---|---|---|---|
| Current | 2d | B, J X | V−Vₐ, r(Y−Yₐ) |
| Correction | t | B(Vdiag−Vₐ), J X | L, 2sY−rYₐ |

The row constant, anchor and diagonal require genuine evaluations. Vₐ and Yₐ are constant across queries of one head. Packed anchor positions differ, especially on the separate final column. Extend each point by zero outside its component and account for additional rank when several points are needed. The doubled expression is checked at the original pre-round value.

## One dictionary per axis

Take disjoint copies of each head for the two types. Scatter an address pair only when its head and type agree. Include the type in the complementary exponent codes of [I0761](I0761-tile-tags.md). The two coefficient vectors on a record are equal. Thus an ordinary degree-two diagonal message at each axis can aggregate both types. At query and key draws ρ,σ the final price is proportional to 1+ρσ. No division by this factor is permitted or needed. This statement concerns the column messages only. The pole, diagonal, opening and address dictionary costs are still required.

Compare with a joined list retaining e,t at each position. Putting the same orientation multiplier on the two slopes already reduces its projection to three columns per axis when projecting t instead of E. Splitting saves another column per axis at the cost of extra addresses, a type bit and larger dictionaries. In the split representation the two streams together fit M+1 addresses per row by [F5737](../Akita/AnchoredCorrection.lean). Address width and the number of heads in a batch can change when adding a type bit. Measure those costs against a genuine distribution.

The [origin identities](../Akita/AnchorOrigin.lean) F5740–F5745 prove the unconstrained projection, completeness, contraction and conditional integer recovery. The [rectangular transfer](../Akita/AxisTransfer.lean) F5746–F5751 uses an arbitrary matrix per record and covers both matched formats, including the tag test. [F5752–F5756](../Akita/AlignedLabels.lean) give the relational multiset bounds and the new packing. Use the uniform coefficient 2s directly, defining s as its half. These results do not by themselves authenticate the columns or provide a complete long-context proof.
