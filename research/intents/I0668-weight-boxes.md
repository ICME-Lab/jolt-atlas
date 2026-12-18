---
id: I0668
from: [I0001, I0406, I0432, I0435, I0577, I0610, I0658, I0665, I0666, F3868, F3869, F3870, F3871, F4556, F4557, F4558, F4559, O0358, O0359, E04729, E04734, E04735, E04736]
keywords: [proof-oriented quantization, dyadic weight, BF16, interval rounding, difference constraints, signed weight width, common stride, cycle certificate]
---

# Which rounding choices create a matrix with a cheaper proof?

Instead of waiting for all [rectangular contrasts](I0666-axis-grid.md) of an existing model to be multiples of g, use some freedom when defining the integer computation. Seek a grid B with a prescribed storage interval and two additive corrections. Keep the registered inference rule and the comparison to the original model explicit. [AdaRound](https://proceedings.mlr.press/v119/nagel20a.html) optimizes choices of rounding using data. [Huang et al.](https://theory.stanford.edu/~barrett/pubs/HYW%2B24.pdf) study verification of an allowed discrepancy after quantization. Our first question concerns exact feasibility for a particular arithmetic structure.

Express finite BF16 targets in fixed-point units as Rᵢⱼ/H. A common positive integer H can clear dyadic denominators. Permit absolute error Eᵢⱼ/H. Fix g>0 and the desired integer grid [l,u]. Choose residues rᵢ and sⱼ for offsets and permit the remaining multiples of g to vary. Ask for

    Wᵢⱼ = rᵢ − sⱼ + g(Bᵢⱼ + pᵢ − qⱼ)
    l ≤ Bᵢⱼ ≤ u,    |H Wᵢⱼ − Rᵢⱼ| ≤ Eᵢⱼ.

Thus the actual public offsets are a=r+gp and t=s+gq. The product, projection and mass division of I0666 would then apply. Search for a necessary and sufficient negative-cycle test for each residue choice. Compare to the [old offset problem](I0577-axis-offsets.md) with a single allowed value in each cell.

An error budget on a coefficient makes no claim about the resulting language model. It is a tractable constraint for constructing candidates. Keep open a second route based on equality or a controlled displacement after the next specified rounding. Include the ordinary scale with step g as a control and charge the storage and evaluation of offsets.

## Two exact tests

[F4567–F4571](../Akita/WeightBoxes.lean) solve a fixed residue choice. Put z=R−H(r−s), entry by entry, and let

    A=ceil((z−E)/(Hg)),    C=floor((z+E)/(Hg)).

Check A≤C in every cell. An admissible B exists for potentials p,q precisely when A−u≤p−q≤C−l. These differences have integer endpoints. Eliminate q in each column by comparing all endpoints. The directed edge through column j from row i to row k has weight (Cₖⱼ−l)−(Aᵢⱼ−u). A negative closed walk rules out feasibility. Otherwise minimum path costs supply integer choices. Take B=max(l,A−p+q).

[F4572–F4576](../Akita/ContrastBoxes.lean) remove the prior choice of residues. Form integer intervals [L,U] for W directly by dividing R±E by H with directed rounding. Fix anchors o,b. For each (i,j) bound Wᵢⱼ−Wₒⱼ−Wᵢᵦ+Wₒᵦ by

    P=Lᵢⱼ−Uₒⱼ−Uᵢᵦ+Lₒᵦ,    Q=Uᵢⱼ−Lₒⱼ−Lᵢᵦ+Uₒᵦ.

Choose Kᵢⱼ with P≤gKᵢⱼ≤Q. For each complete K, run two independent tests.

1. Apply F4568 to [L−gK,U−gK] to find offsets a,t with W=gK+a−t in the allowed boxes.
2. Apply [F3870](../Akita/AxisOffsets.lean) to K and [l,u]. This gives B=K−p+q in the storage interval.

Use the same W with B by replacing a,t by a+gp,t+gq. Conversely the anchored contrasts of any witness B supply such a K. Thus these tests are exact. When Q−P<g for every rectangle, use K=floor(Q/g) directly. A false choice at an empty rectangle cannot pass both systems. There is no combinatorial search in this case.

The width of a contrast interval is the sum of four integer interval widths. The box test may overestimate that width when indices coincide. It remains sufficient to take the indicated short-interval branch. For large tolerances, either parameterization may require many choices. These tests place no bounds on the offsets themselves. Additional bit limits or costs for these vectors affect the design problem.
