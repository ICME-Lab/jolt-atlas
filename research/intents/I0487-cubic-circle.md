---
id: I0487
from: [I0001, I0443, I0453, I0454, I0457, I0458, I0459, F3019, F3101, F3102, O0179, O0181, O0183, E03462, E03463, E03467, E03468]
keywords: [SwiGLU, cubic polynomial, fixed radius, exact RMS normalization, uniform error, integer lower bound]
---

# Can a cubic replace a gated layer once all inputs are normalized?

A [ray test](I0454-bilinear-units.md) found four incompatible values for a quadratic. But varying the radius may use states that the normalizer never produces. A cubic could also retain a term in U G², the first correction to the bilinear product. Compare the odd and even decomposition of [SPA](https://arxiv.org/html/2610.32065v1). Investigate a single fixed sphere and permit all cubic coefficients to depend arbitrarily on the registered weights. Keep a final rounding.

## A circle with integer normalization

Take any three different input coordinates a,b,c. At each of the ten points (t,s) satisfying t²+s²=25 and t≠0 use

    X = 409(t eₐ + s e_b) + 100 e_c.

F3316 gives S=4192025, d=1+floor√(4S+4295)=4096 and r=floor(2²⁸/d)=65536. For every integer channel multiplier mⱼ in the [v16 arithmetic](I0443-virtual-swiglu.md), Hⱼ=floor((mⱼ Xⱼ r+32768)/65536)=mⱼ Xⱼ. These are small signed integers, even for mⱼ=8. Every fixed linear read of H is affine in t,s. The raw residual inputs are allowed by this local normalizer. No prompt reaching them is assumed.

## A linear test

Define Δ(t,s)=f(t,s)+f(t,−s)−f(−t,s)−f(−t,−s). Test

    M(f) = 15 Δ(3,4) − 20 Δ(4,3) + 7 Δ(5,0).

For a cubic only the monomials t, t³ and t s² contribute. On this circle the last is 25t−t³. Both remaining columns have zero weighted sum. F3317 covers all bivariate cubics and F3318 also covers sums of products of three affine reads. These include ordinary bilinear terms with a constant third leg, modified Gate and Up matrices, an arbitrary third dense matrix, offsets, a linear skip, and arbitrary real mixing at Down. Changing width alone does not remove the restriction. A fresh nonpolynomial operation or intermediate rounding can.

The sum of absolute coefficients is 168. With one final rounding, F3319 gives |M(f)|≤168 ε+84 for a uniform output error ε measured in final code units. This test uses the actual rounded outputs directly. No rounding error from reconstructing the reference needs to be added. For integer candidate outputs take the ceiling of the resulting lower bound and clamp at zero.

## What it decides

The [complete layer calculation](../observations/O0200-cubic-circle.md) supplies an obstruction at every tested output of every layer. F3320 proves the numerical implication for ten explicitly supplied values. The theorem takes the observed values from a checked trace calculation as hypotheses. See [CubicCircle](../Akita/CubicCircle.lean) and [axioms](../../bench/akita-opening-chain/results/cubic-circle/axioms.log).

This closes the exact all-cubic replacement of the full function on this relaxed domain. It leaves open replacement of a subset while keeping other labels, a piecewise cubic with verified region membership, and approximate inference when the large errors are sufficiently rare. A polynomial evaluated modulo the proof characteristic with an inference-visible wrap has a different function and needs its own accuracy test.
