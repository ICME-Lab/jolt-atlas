---
id: I0777
from: [I0154, I0194, I0201, I0289, I0342, I0749, I0751, I0772, F1226, F1229, F1231, F1317, F2004, F2005, F2007, F2010, F2011, F4369, F5569, F5573, O0412, E02360, E05325, E05455, E05460, E05498, E05499]
keywords: [interior fraction, alternating rank, inherited scalar, two transitions, weighted sumcheck, mixed endpoint, correction]
---

# Does a scalar interior layer have to recover its raw children?

The [interior fraction comparison](I0289-projected-fractions.md) required a fresh projection at every level. It charged 4m products for recovering raw coordinates from scalar children of 2m parents. The [scalar leaf](I0749-scalar-leaf.md) sends mixed coordinates directly into a linear test. A nonlinear successor can also consume exactly that claim if the rank is allowed to alternate.

## Two transitions

Start with the two fixed raw parent claims (N,D) at an inherited point. For children u/A and v/B the merge has N=uB+Av, D=AB. Fix the sibling claims for T=uv at the same suffix before t is drawn. These are projections of pointwise products. Descend a scalar layer from

    T+tN+t²D = (u+tA)(v+tB).

Send only the two terminal scalar children, which are projections of u+tA and v+tB. Retain them as the two inherited endpoints of the next layer. Keep the ordinary child draw. Do not ask for another tag. At the next merge the rank-two expression uB+A(v+tB) equals N+tD with the same inherited t. Descend it and send all four raw values in the usual convention. Resume with a fresh projection, possibly using another such pair. The existing scalar leaf remains separate and must receive raw claims. No division by t is ever required.

The first coefficient order is reversed relative to I0749. Fixing T late would allow a forged primary pair to pass even when t=0. Changing the message order or the coin schedule needs a distinct transcript domain.

## Cost and soundness target

The scalar transition sends two T fields before its tag and saves two terminal fields. The next transition has its usual messages. A pair consumes one fewer tag. False primary coefficients eliminate at most two field units before the first weighted check. If that fails to repair an error, the two inherited scalar claims of the second transition cannot both be true. Its scalar endpoint risk applies conditionally on the whole first transcript. This gives the same numerator 2+2d+2(d+1) as two direct transitions for depths d,d+1.

Using the F2011 schedule, the first transition costs 16m−6 products with stored T, 18m−6 if T is recomputed, against 19m−9. The second is unchanged. On ascent use (A+u)(B+v)−AB−uv for the numerator when retaining T. The extra memory traffic could reverse the comparison. Check the whole CUDA graph, the real 4B verifier, instruction costs and the arena, including the final scalar leaf, before changing any release.
