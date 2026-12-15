---
id: I0278
from: [I0001, I0125, I0144, I0158, I0162, I0184, I0193, I0266, I0277, F0058, F1720, F1861, F1877, E02266, E02267, E02268, E02272, E02273, E02274, E02275, E02276, E02277, E02278]
keywords: [zero plateau, integer softmax, moment bound, block certificate, triangular numbers, convex quadratic, shifted keys, modular comparison, Akita]
---

# Can one integer prove that a whole block of exponentials vanishes?

For a quantized exponential identically zero at integer gaps D≥T, write d=D−T. If every d on a block is nonnegative, none of the block's keys needs an exponential read. The [optional mark](I0277-marked-maximum.md) remains on the explicit complement. First authenticate that the candidate maximum is attained in the row. Then prove nonnegative gaps on explicit keys and the stronger d≥0 on certified blocks. Actual score bounds apply before assuming the selected value is maximal. If no blocks qualify, use the original exact method.

## A family of one-sided bounds

For a block of n>1 positions, S=Σd and R=Σd², the sufficient condition Σ(d−c)²≤c² at c>0 excludes a negative d. For S>0 some real center passes exactly when S²≥(n−1)R, by minimizing R−2cS+(n−1)c². The all-zero block is immediate by inspection. The small shifts near the boundary matter if we exploit integrality.

Let H(x)=x(x−1)/2. Both roots are consecutive integers and H(x) is a nonnegative integer on the whole lattice. For an integer c≥0 the test is

    Σ H(d−c) < H(−1−c).

One negative d would violate it by itself. The leading coefficient is one half. A quadratic taking integer values at all integers has integral second difference, so a strictly convex one cannot have a smaller leading coefficient. In a field of odd characteristic H uses a constant multiplier and a product. There is no parity source.

## An upper bound within this class

Consider a common quadratic p with a minimizing integer c≥0. Let u=p(c−1)−p(c) and v=p(c+1)−p(c). Both are nonnegative. The exact identity

    p(x)−p(c) = u H(x−c) + v H(x−c+1)

shows that Σ[p(d)−p(c)]<p(−1)−p(c) implies success of at least one triangular test at c or c−1. At c=0 the latter has threshold zero and cannot pass. This covers integer coefficients and rational coefficients after positive scaling. It does not constrain tests using different quadratics for individual keys, additional moments or other relations.

For f(c)=H(−1−c)−ΣH(d−c), the change f(c)−f(c−1)=S+1−(n−1)c. With S≥0 the maximizing center is ⌊(S+1)/(n−1)⌋. It bounds the attainable coverage even if every block were free to choose its center. [F1880–F1890](../Akita/MomentTail.lean) and [the axiom checks](../../bench/akita-opening-chain/results/moment-tail/axioms.log) cover these claims and the following lift.

## Sound modular comparison

Use the slack w=H(−1−c)−1−ΣH(d−c). Range-check 0≤w<U and enforce the equality in the field. For the actual characteristic P, require H(−1−c)<P and nH(−A)+U−1<P if |d−c|≤A. The slack belongs in the second bound. Simply bounding the sum by P would permit wrap by adding a positive slack.

Choose an integer vector K₀ for each KV head. Set zᵢⱼ=Qᵢ·(Kⱼ−K₀). The maximum m′ is shifted by the row constant Qᵢ·K₀. Both D and the offset from the diagonal are unchanged. On a participating row prove 0≤cᵢ=m′ᵢ−T<2³⁰. Then dᵢⱼ−cᵢ=−zᵢⱼ. Authenticate bounds on the query and centered-key squared norms. Take A as the ceiling of the square root of the product of these bounds. The triangle inequality on two absolute scores is no longer needed. With U=2⁶⁰ and four short range reads per block, only three signed words are needed to recover w. A public center can be chosen after seeing the data, but fix it before projecting the claims. Do not rely on a private center's declared width without checking it.

## Costs that could overturn a witness saving

A public map of certified blocks exposes a pattern of scores. It changes both the coefficient computation and communication. A dense map of aligned B-key blocks can itself cost Θ(Tokens²/B) bits per head. Put full blocks on a common low-key axis. The moment read shares one coefficient per block. Its first log₂ B rounds admit the [weighted Gram expansion](I0162-energy-window.md) and leave one projected score per block. Price that work and any second low-key projection of the ordinary reads. The prover still forms all the raw scores. To justify deployment compare against the [one-word alphabet](I0274-gap-alphabet.md) and [the marked Q10 reduction](I0277-marked-maximum.md), including norm and row tests, surviving binary padding and the extra Akita forms.
