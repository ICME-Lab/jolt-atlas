---
id: I0294
from: [I0001, I0069, I0145, I0149, I0172, I0177, I0220, I0266, I0290, I0291, I0292, F0111, F0114, F0663, F0665, F1502, F1505, F2030, F2043, E02387, E02389, E02390, E02391]
keywords: [Cauchy matrix, additive dictionary, sublinear verifier, rational terminal, multipoint evaluation, multilinear weight, Akita]
---

# Can a verifier read a large reciprocal table without scanning it?

The [direct bin reduction](I0220-direct-bins.md) avoids a public fraction tree in the transcript. Its verifier must evaluate a multilinear extension of public reciprocals. A table with four million possible residuals in [the byte representation](I0291-tiled-plateau.md) makes this a concrete obstacle. Use the geometry of the last query first.

## Separate coordinates

Assume the live keys on one rectangular part of the public table are exactly aᵢ+bⱼ and the coefficient of the terminal query is uᵢvⱼ. A multilinear equality query automatically gives this factorization across disjoint bits. For a pole z the required scalar is

    Σᵢ Σⱼ uᵢ vⱼ /(z−aᵢ−bⱼ).

The desired object is the contraction on the original Boolean entries. The reciprocal of the interpolated denominator would generally give a different result. Use the [classical Cauchy matrix-vector calculation over a field](https://eccc.weizmann.ac.il/report/2011/076/revision/1/download/#page=18). Let B be the distinct low keys, and form

    D(X) = ∏_{b∈B} (X−b),
    N(X) = Σ_{b∈B} v(b) ∏_{c∈B, c≠b} (X−c).

If there are repeated low values group their weights first. Evaluate both polynomials at X=z−aᵢ. Reject if any denominator there is zero, even when the corresponding numerator or equality weight is zero. Otherwise sum uᵢ N(X)/D(X) over the high points with batched inversion. Reuse the same polynomials for both poles at the same terminal. There is no message, new challenge, or change of the accepted equality. This also works for a sum of a few product masks by linearity.

On n low and O(n) high positions [subproduct and remainder trees](https://flintlib.org/doc/algorithms/polynomials/subproduct-tree.html) allow O(M(n) log n) arithmetic operations where M(n) is the usual polynomial multiplication cost. This is sublinear in the total n² for sufficiently fast multiplication. It does not give a speedup with every polynomial implementation. One can translate the two polynomials by z and evaluate them at the fixed points −aᵢ. This allows precomputing a base-field tree on small integer grids. Charge the setup and all evaluations when comparing with a direct scan.

## Reuse the low cube

For an additive low axis with independent bit shifts, start at (N,D)=(1,X). To append a bit of shift d and evaluation coordinate x take N′(X)=N(X−d), D′(X)=D(X−d) and use

    ((1−x)ND′+xN′D, DD′).

This uses the same child polynomials at both siblings. Each new degree is at most twice the previous denominator degree. The denominator detects even collisions on zero-weight branches. If shifts are computed by factorial convolution, require invertible factorials through the largest degree. All examples here lie below the characteristic.

For Q10 at four windows write the residual as

    (t·192·2²⁰ + h·2048) + j,     t<4, h<512, j<2048.

The two axes each have 2048 points. For the clipped 12-bit example write the window number as 8t+y, and combine y with the 128 low residuals. Use 585 complete rows of 1024, then 768 separate entries. The known marker and small second alphabet in [the split histogram](I0292-deficit-lookup.md) can be checked separately. Absent padding must not cause extra rejections. If the prover reduces a padded table whose unused coefficient is zero, evaluate only the live part here.

## A larger class of integer alphabets

The same method works for a key (a y+b)/(c y+d) with row-dependent coefficients and low variable y. Require c y+d≠0 throughout. Write p=zc−a and v=zd−b. For p≠0 the reciprocal at this key is

    c/p + (cv−dp)/p² · 1/(−v/p−y).

Use the corresponding Cauchy points and the low mass. When p=0 reject v=0 on a nonempty row. Otherwise use the low mass and first moment against (c y+d)/v. These formulas also permit row-dependent scales. They make no assertion about arbitrary integer lookups.

[F2045–F2055](../Akita/CauchyTerminal.lean) and the [axiom checks](../../bench/akita-opening-chain/results/cauchy-terminal/axioms.log) cover the algebraic contraction, denominator rule, coordinate split, remainder descent, shifted numerator recurrence and fractional linear cases. This changes a verifier computation. All original table work for the prover remains to be evaluated.
