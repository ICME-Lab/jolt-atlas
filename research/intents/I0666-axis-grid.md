---
id: I0666
from: [I0001, I0110, I0129, I0435, I0493, I0577, I0658, I0661, I0665, F0347, F0521, F0522, F2959, F3868, F3870, F3871, F3872, F4527, F4554, O0358, E04726, E04727]
keywords: [affine quantization, lossless weight compression, row mass, common divisor, rectangular contrast, alternating cycle, rounding certificate, integer GEMM]
---

# Can a single grid reduce both a matrix product and its rounding certificate?

The [residue test](I0665-residue-queries.md) favors computing a short integer product before restoring known low bits. The [axis offset](I0577-axis-offsets.md) argument fits signed integers in a small interval after subtracting two public vectors. The [mass rule](I0435-common-mass.md) can make a complete row sum a multiple of a chosen stride. These questions met in the [dependency scan](../observations/O0358-theorem-transfer.md) because the path criterion, projection formula and mass identity each had no theorem use outside their own file.

For a nonempty integer matrix W and positive g, ask when

    Wᵢⱼ = g Bᵢⱼ + aᵢ − tⱼ,    l ≤ Bᵢⱼ ≤ u

is possible. Does imposing the residue restriction force an additional loss in width, beyond rounding the scaled width to an integer? Can the row and column offsets be projected without reconstructing W? What changes when the next operation is signed fixed-point division?

Allow arbitrary exact offsets for the feasibility question. A particular system must also account for how those offsets enter registration, integer bounds and the online computation. In particular a bound on B does not bound a.

## Exact feasibility and division

[F4556–F4561](../Akita/AxisGrid.lean) give two independent tests. Choose one row o and column b. Require

    g divides Wᵢⱼ−Wₒⱼ−Wᵢᵦ+Wₒᵦ for every i,j.

Then check the ordinary closed-walk test of [F3870](../Akita/AxisOffsets.lean) on W with interval [gl,gu]. Both are necessary, and together they suffice. After subtracting canonical offsets the matrix entries are multiples of g. Floor the residual row and column potentials separately after division by g. Both bounds still hold. Thus there is no extra width penalty for the residue condition. In particular the minimum feasible difference u−l is the ordinary minimum difference divided by g and rounded up, provided the contrast test passes.

For any commutative ring, F4558 projects the two offsets on their own axes. On integers suppose Σxᵢ=gm, use the fixed denominator gd with d positive, and add a common bias c before floor division. Every output is exactly

    floor((floor((Σxᵢaᵢ+c)/g) + ΣxᵢBᵢⱼ − m tⱼ)/d).

This uses one common floor and a shorter division for each column, including negative numerators. The use of a mass construction in F4561 does not assert that an arbitrary value or hidden-state matrix has this sum. It applies to the operand that actually carries the certified mass. A subsequent projection needs its own argument.

For nonnegative inputs summing to M, every partial sum after replacing xᵢ by representatives of magnitude at most xᵢ and Bᵢⱼ by values of magnitude at most h has absolute value at most Mh. This can improve an accumulator test based on the worst product times the inner dimension. It assumes the device preserves the integers and products within the stated limit. Reconstructing masses, forming the offset reads and implementing any lifted division are distinct obligations.
