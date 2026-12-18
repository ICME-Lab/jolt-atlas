---
id: I0682
from: [I0001, I0330, I0331, I0658, I0669, I0681, F2329, F2330, F2333, F4577, F4579, O0358, O0364, E04744, E04748, E04779, E04808, E04811, E04812, E04813]
keywords: [half-open interval, rational alternative, Farkas certificate, uniform grid, common affine phase, asummability, rounding pullback, balanced input]
---

# Can two collections of rows certify that no precision works?

Pull each allowed output interval back through the integer linear part of its read. The remaining free parameters appear in a finite family of half-open rational cells Lᵢ≤Aᵢz<Uᵢ. For a nonnegative input with positive mass, increasing all parameters slightly moves away from every lower boundary. Determine whether infeasibility, even after refining the fixed-point grid arbitrarily, has an exact witness in the form of two nonnegative weighted collections of rows. The aggregate inputs should be identical but the required lower total at least the allowed upper total.

The [rational alternative](I0330-rational-alternative.md) has no strict inequalities. The [coupling argument](I0331-axis-couplings.md) identifies matching marginals for attention. Try strict separation with a homogeneous scale variable and then recover an ordinary finite dyadic grid. Compare [Gordan's theorem](https://www2.isye.gatech.edu/~nemirovs/OPTI_LectureNotes.pdf#page=115), the [Chow and Elgot test for positive Boolean threshold functions](https://arxiv.org/pdf/1303.0944#page=4) and [RLibm's pullback of output intervals](https://dongura.me/publications/rlibm_POPL2021.pdf#page=3). The new question concerns one linear correction shared by multiple rounded integer responses on a specified family of inputs.

## Criterion

Write Aᵢ for the entire input to the correction, including any coordinates for adjustable offsets. Assume there is one vector h with Aᵢh>0 for every i. This holds with h the vector of ones for nonnegative inputs of positive mass. An additional constant coordinate also suffices for signed inputs. All coefficients are rational, with finite row and coordinate sets.

The following are equivalent.

1. There is an integer vector w at some positive denominator n with Lᵢ≤Aᵢw/n<Uᵢ on every row.
2. Such a vector exists for some power of two.
3. Such vectors exist for every sufficiently large integer denominator.
4. Whenever nonnegative rational p,q have ΣᵢpᵢAᵢ=ΣᵢqᵢAᵢ and some weight is positive, then ΣᵢpᵢLᵢ<ΣᵢqᵢUᵢ.

The last condition gives a certificate of failure whose verification uses only arithmetic. Clear denominators in a violating pair of mixtures to obtain integer multiplicities. With constant positive mass, the two collections have the same number of rows. Matching aggregate inputs can require different rows on each side. Merely testing intersection of all intervals at each input cannot detect that obstruction.

## Proof

- [F4728–F4730](../Akita/StrictAlternative.lean) apply F2330 to the lifted closed inequalities Aᵢz′−bᵢλ≤−1 and λ≥1. Division by λ gives Aᵢz<bᵢ. A nonzero nonnegative combination cancelling all original variables with nonpositive cost is precisely the obstruction.
- [F4731–F4734](../Akita/CellBalance.lean) apply the strict alternative to the two signed copies of each row. The lower copy has coefficients −Aᵢ and cost −Lᵢ. The upper copy has coefficients Aᵢ and cost Uᵢ. Moving a small positive distance along h opens all closed lower faces while preserving the upper slacks. This uses finiteness.
- [F4735–F4738](../Akita/CellMesh.lean) convert strict rational feasibility back to fixed-point integers. At a strict solution z take the smaller margin mᵢ of each row. For any n exceeding every Σᵥ|Aᵢᵥ|/mᵢ, take wᵥ=ceil(nzᵥ). The error on the scaled read is at most the absolute coefficient sum. This proves the eventual guarantee without imposing nesting on the grid denominators.

Without an increasing direction, 1≤3z<2 and −1≤−3z<0 force z=1/3. A dyadic solution need not follow even though a rational one exists. For a single shared scalar offset take all Aᵢ=1. A largest lower endpoint and a smallest upper endpoint then suffice, recovering the form of the [diameter test](I0669-corner-reads.md).

## Use in quantization

For fixed integer columns B and fixed integer offsets t, take Lₓⱼ=M yⱼ(x)−x·Bⱼ−tⱼ and Uₓⱼ=Lₓⱼ+M. A shared correction x·z must enter this interval. If a column offset is free and real, append its indicator to the row and omit it from L. The aggregate test now also matches the total multiplicity on that column. If instead the offset must be integral, the criterion applies after choosing it. Refining the common fixed-point grid does not implement a free continuous column offset when a constraint requires one common low remainder.
