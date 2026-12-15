---
id: I0317
from: [I0273, I0297, I0314, I0315, I0316, F2243, F2252, E02502, E02503, E02508, E02511]
keywords: [Walsh transform, Boolean cube, weighted uncertainty, error correcting code, signed shift, butterfly, projection, distance]
---

# How many signed shifts does a two-basis projection need?

Consider a block of b=2^m positions. Take r copies of the original words and s copies of their unnormalized Walsh transform H. Give each copy of each position an independent uniform signed monomial. Fix every discrepancy before the draw. [The component argument](I0316-visible-component.md) reduces the test to a question about support on a Boolean cube over a field of odd characteristic.

## A sharp weighted distance

Compare [Meshulam's divisor interpolation over the complex numbers](https://arxiv.org/abs/math/0312407). For this particular transform the simultaneous minimum of the two weighted support sizes can be computed directly over the required fields. For x≠0 put D(m,r,s)=min (r wt(x)+s wt(Hx)). Then

    D(0,r,s) = r+s
    D(m+1,r,s) = min(D(m,r,2s), D(m,2r,s)).

Split x=(u,v) across the first bit. The transform has halves Hu+Hv and Hu−Hv. If one input is zero, the other contributes twice its transformed support. Otherwise choose the input with smaller support. Its input weight can be doubled and its transformed weight charged once, since a nonzero term cannot vanish in both outputs over these fields. To attain the two alternatives, use (u,0) or (u,u) with the corresponding minimizing u. Expanding the recursion amounts to minimizing r·2^j+s·2^(m−j) over 0≤j≤m.

For m=7, r=5, s=3 the minimum is 88. This exceeds the [82-step threshold for 128 lanes](I0315-lattice-returns.md). With disjoint blocks of the same shape, a nonzero error has a nonzero block. The shifts must be independent across blocks for the same full-tape argument. Eight shifted additions per original word suffice on a stored pair of bases. Computing the second basis online adds seven levels of addition or subtraction per word. The decoder and the registration check must use the same linear action.

## The shortness question

Each Walsh block multiplies the total squared magnitude by b. The repeated code therefore has energy (r+bs) times that of the original, or a factor of 389 here. This matters for the digit count of the projected witness accepted by Akita. The minimum support and the per-word arithmetic do not by themselves imply a saving in proving time. Compare the cost of precomputing the second basis, the exact range at the same honest failure target, and the possibility of a different integer representation before selecting a code.

[Theorems F2253–F2261](../Akita/WalshDistance.lean) and [axiom checks](../../bench/akita-opening-chain/results/walsh-distance/axioms.log) cover the transform, energy, sharp support, integer code and one concrete distance.
