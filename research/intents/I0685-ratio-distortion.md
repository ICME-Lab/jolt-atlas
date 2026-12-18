---
id: I0685
from: [I0278, I0432, I0448, I0608, I0684, F1880, F1881, F3055, F3057, F4091, F4755, F4756, F4765, F4766, F4767, F4768, E04686, E04838, E04844, E04845, E04846, E04847]
keywords: [RMS normalization, nearest integer, fractional programming, relative distortion, squared error, integer chord, half ties]
---

# How much squared error can the ratio rule add over optimal rounding?

For a real normalized target u of length R there is a best integer code, obtained by rounding each coordinate. [The ratio rule](I0684-ratio-direction.md) moves the row along its ray before rounding. A small radial displacement can change every coordinate. Seek a relative error bound against every integer competitor, including when the reference error is zero. Identify the exact extremizers and the role of ties. The comparison concerns the integer output before any learned gain.

## Sharp local guarantee

Let n be the width, b a positive integer, R²=n b², a=‖X‖/R, e(z)=‖X/a−z‖², d=p/q the certified scale and h its signed half-up code. For every integer z,

    (4b²−2b+1)e(h) ≤ (4b²+2b+1)e(z).

[The comparison](../Akita/RatioComparison.lean) has no lower threshold on e(z). At b=256 the maximal relative increase in squared error is about 0.39139%, at 1024 it is about 0.09771%. This bounds one normalized vector at fixed input. It gives no relative bound on an individual coordinate, a later logit, or an end-to-end task score.

Use D(z)=R²+‖z‖², N(z)=2⟨X,z⟩, K=4b²+2b+1 and J(z)=pD(z)−qN(z)≥0. The [exact real expansion](../Akita/RatioScale.lean) gives

    qa e(z) = (qa−p) D(z) + J(z),    0 ≤ 8b²(qa−p) ≤ p.

J(h)=0. The denominator of h can exceed that of the best rounding. For kᵢ=|hᵢ−zᵢ| and L=Σ|hᵢ|, [the integer comparison](../Akita/RatioPenalty.lean) gives

    J(z) ≥ p Σ kᵢ(kᵢ−1),
    p [K(D(h)−D(z))−4b D(h)] ≤ 4b² K J(z).

At kᵢ=1 the needed nonnegative term is (4b²+1)(|hᵢ|−b)(|hᵢ|−b−1), from the same consecutive products used for [integer softmax tails](I0278-moment-tail.md). For larger moves the shortfall pays the extra quadratic cost. Summation drops ‖h‖²−L−R²≤0. Thus the relative inequality even retains K J(z)/(2qa) on its left. A bound on the number of changed entries is unnecessary.

## Sharpness

Take R=2b, h=(b,b,b+1,b+1), X=2h−1 and d=2. The real target is a slight contraction of X/2. Its componentwise nearest vector is h−1. [F4779–F4781](../Akita/RatioTies.lean) prove that the score ties, that the competitor has strictly positive error, and that the relative bound is an equality for every b≥1. Applying F4778 to any other competitor proves h−1 minimizes the error. Each of the four words differs. At the same scale a zero-sum h on the sphere gives the distinct equality case in the angular bound.

The theorems above use integer R. This restriction admits the equality example at every b. A representation by identical copies can extend the comparison to nonsquare widths. For exact comparisons to a stabilized model one must specify the stabilizer coordinates, the target radius and which coordinates enter the error. A bound on an augmented vector relative to its own optimum need not compare the unaugmented subvector to its optimum.
