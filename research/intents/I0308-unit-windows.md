---
id: I0308
from: [I0001, I0053, I0265, I0303, I0306, I0307, F1734, F2128, F2129, F2153, F2158, F2159, F2165, F2166, O0121, E02462, E02465, E02466]
keywords: [signed digit, interval allocation, uncrossing, peak mass, quantized matrix, shift action, independent box]
---

# Can distribution and capacity change the number of radix slots?

The [shift rank](I0307-shift-rank.md) constrains linear reads. Magnitude constrains admission to a physical signed digit. Take a box of independently variable input digits of magnitude at most c>0. Limit each signed output to magnitude M and put N=⌊M/c⌋. This is sufficient for such inputs even if their actual digits are dependent. Necessity below is for the independent box only.

## A second obstruction

Let vᵢⱼ be the encoded coefficient at scalar position i of input feature j. Input digit k acts by a fixed signed permutation with source position σₖ(i). Then each output coefficient fits precisely when

    Σₖⱼ |v_{σₖ(i),j}| ≤ N.

Choose signs independently to see necessity. Even the best placement into D positions with e input digits must therefore obey

    e Σᵢⱼ |vᵢⱼ| ≤ D N.

This bound can remain useful when the number of independent columns is small. A cyclic window that attains a large peak can still fail even when the total mass passes. Conversely, a sparse column representation can cost extra positions to satisfy the rank bound. These constraints concern one fixed encoded matrix. Different encodings can change both numbers.

## Exact cost in a tractable case

Take one row with d weight digit degrees 0 through d−1 and input length e≥d. Use the [signed units](I0306-digit-axis.md) of the fixed balanced expansion. Let mₐ be the mass at degree a. Each copy uses one interval. Move the minimum assigned degree l in that copy to index zero and restore bˡ in its output decoder, for radix b. With maximum assigned degree r the copy needs e+r−l positions. Both the shift action and the decoded value survive this change.

Every weight unit overlaps every other one at a common output degree within its copy because e≥d. A nonempty copy is feasible if its mass is at most N. The sum of the lengths is e times the number of copies, plus one for each cut between successive integer degrees crossed by a copy, counted with multiplicity.

Order units by degree. Relabel copies in order of their minimum degrees and sort those labels while retaining exactly the same counts. After sorting, at most one copy crosses a given cut. If no original copy crossed a cut, the units to its left were exactly those in a prefix of the ordered labels. Sorting preserves the size of that prefix and keeps the cut empty. The total length cannot increase. A consecutive fill with the least possible number of copies has at most d−1 extra positions, less than the price of even one more copy. This argument also handles gaps in the set of occupied degrees.

One can avoid expanding the units when computing the best cost. Partition the occupied degrees into consecutive groups. For each group from l to r charge

    e ⌈(Σ_{l≤a≤r} mₐ)/N⌉ + r−l.

Minimize the sum by a shortest path on degree boundaries, ignoring empty groups at zero cost. For any allocation, split where no copy crosses. Each resulting group needs at least the displayed number of copies and every internal cut costs at least one. Conversely, consecutively filling that many copies within each chosen group costs at most the displayed amount. These two inequalities give equality of the minima. The additional assumptions here matter. For e<d, some degree pairs do not overlap and the total mass of a single copy can exceed N. Independently distributed columns, cancellation and alternative coefficient lists also need their own analysis.

## Charging the layout

The interval total ignores wasted space at ring boundaries. A fixed order of rows and variable start positions can make an ordinary multilinear read more expensive than an aligned tensor layout. Charging one full R per copy can also miss a packing benefit. Compare a public image per occupied feature and block, including placement, against a common feature partition that inserts extra zeros. A proof using a measured frequency must have a way to authenticate that frequency or remain valid without it.

[Theorems F2170–F2179](../Akita/UnitWindows.lean) and [axiom checks](../../bench/akita-opening-chain/results/unit-windows/axioms.log) establish the box and mass conditions, cut accounting, label sorting, consecutive capacity and slot addressing. The choice of a partition algorithm and its implementation remain separate.
