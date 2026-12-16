---
id: I0535
from: [I0001, I0053, I0079, I0111, I0114, I0171, I0177, I0272, I0306, I0312, I0404, I0456, I0527, I0532, I0533, I0534, F1806, F3116, F3577, F3580, F3590, O0240, O0242, O0244, E03738, E03746, E03747, E03748, E03749, E03750, E03751, E03752, E03753]
keywords: [Akita, model opening, digit axis, two refinements, signed slots, multilinear extension, quadratic restriction, affine line, public corrections]
---

# Can one ordinary opening read a model with two independent refinements?

The [three-factor rule](I0532-level-product.md) asks for a reading of A₀+z A₁+z² A₂. Each coefficient is a matrix and the two refinements of interest here lie in [−4,3]. Evaluate at the same matrix point after all [orientation and product checks](I0456-routed-ffn.md). Challenge z can differ from the decoding point of the actual registered model. For example A₀=−1,A₁=4 is the same number as A₀=0,A₁=−4 at 1/8, but the first choice fails the required centered digit interval. Even a unique decoding at every Boolean address does not supply all projections of its digits from one off-grid evaluation.

## Alternatives

One choice uses [independent columns](I0111-columns.md) at a common matrix point. A second choice uses one base array and two faces of a short array. At z≠−1 read the latter at z/(1+z) and multiply by z(1+z). A fixed two-face layout must also specify how to handle z=−1. Storing A₁,A₁+A₂ as signed four-bit faces and evaluating at z works at every point. The second face then lies in [−8,6]. The registration and opening must bind those exact data. Another total version is to bind one endpoint before a random line check.

For a square of four signed entries of width b let B=2ᵇ. Take the slots in order (p,q,r,s) with

    A₀ = p+B q+B/2+B² h,    A₁ = r,    A₂ = s.

Choose h to leave the base in [−B²/2,B²/2), then use the low remainder displaced by B/2 and the signed high quotient. Authenticate any [sparse correction](I0053-weight-digits.md) and bias independently. A public shift per output or input channel can also be subtracted before this encoding. It contributes a separate term at degree zero and requires a public evaluation. The complete table, masks, orientation and any padding must be fixed before the matrix challenges. Keep the digit axes free through the projection. The following formula acts on the four projected values. It works over any field with 1+B nonzero.

## Restrict the square to a line

An ordinary scaled multilinear point has a rank-one coefficient matrix. The desired coefficients have determinant z(z−B). To handle every z, write

    R = z+z²,   S = B+z²,   T = 1+B+R.

Choose a,b′ with b′ nonzero and Ta+Rb′=S. For T≠0 take b′=1 and a=(S−R)/T. For T=0 take a=0 and b′=S/R. In that case R=−1−B and S=−1−z are both nonzero. For the ordinary multilinear interpolation P of the square, with p,q on the first row and r,s on the second, put G(t)=P(t,a+b′t). Its coefficients obey

    T G₀ + R G₁ + (z²−aR)G₂/b′ = p+B q+z r+z² s.

Indeed this functional assigns moments 1,x,y,xy the values T,R,S,z². Bind the target, send two coefficients and infer the other using T or R before drawing t. Check G(t) from the ordinary opening at the original matrix point augmented by (t,a+b′t). When the opening returns many values, combine the columns using the fixed coefficients of the target. Use fresh independent mixing first for several separately binding claims. The proof does not require separate evaluation of the four slots for each claim. Line sharing requires the same radix and z or an additional reduction.

[F3592–F3597](../Akita/LevelModel.lean) prove the obstruction, line selection, restriction, linear combination and a bound of two accepting points for a fixed false claim with true evaluations. [Axiom audit](../../bench/akita-opening-chain/results/level-model/axioms.log). Include the costs of every earlier claim, each additional scalar, all correction data and Akita security separately. A reduced number of returned field elements does not imply a shorter source scan.

[Two faces on each matrix](I0539-two-faces.md) are enough for a different approximation retaining a coarsely labeled mixed term. The chart a,a+b works at every argument. Its carry freedom has a measurable numerical consequence, since it changes the operators before full recomposition.

The [actual signed openings](../observations/O0250-level-opening.md) favored the low group separated from the base for warm time, but the square for bytes and verification. Use both controls when testing two faces. Hold the external mixture fixed and include public offsets and all extra point reductions.
