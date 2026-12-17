---
id: I0552
from: [I0001, I0051, I0468, I0469, I0472, I0473, I0475, I0488, I0505, I0516, I0521, I0522, I0523, I0525, I0529, I0544, I0546, I0549, I0550, F2071, F3197, F3198, F3199, F3201, F3236, F3237, F3238, F3239, F3245, F3248, F3249, F3257, F3323, F3410, F3522, F3667, F3711, O0186, O0235, O0240, O0252, E03857, E03862, E03864, E03868, E03872, E03873, E03874]
keywords: [Akita, signed coefficient, integer convolution, successive divisibility, weak opening, composite divisor, normalization, coarse direction, squared norm, prefix]
---

# Can the same short product certify a coarse normalized direction without a preliminary filter?

The [direction grid](I0546-direction-grid.md) wants a small A and J at each channel. The [centered filter](I0516-centered-lanes.md) needs another random projection of this matrix. Reconsider the [short source argument](I0472-packed-division.md). A different choice of radix and divisor may make that projection unnecessary.

## Divide a product twice

Take the true integer prefix X at this row, including any known scale factor. The previous direction and the registered update must give independent bounds on X before using any representative of the current direction. Let the field equation assert

    61d A = M = X+floor(d/2)−R−dJ,

with integer 0≤R<d and |J|≤30 supplied by separate membership proofs. An [odd interval dictionary](I0550-corner-stride.md) can handle a full band of d. With |X|≤U, each |M|≤U+31d. Work in one complete negacyclic carrier word with the same d, using the [stationary split](I0475-orbit-divisor.md). Suppose αA=Z in that ring at P, ‖α‖₁≤K, α nonzero and ‖Z‖∞≤B. Require

    K(U+31d)+61dB < P.

Then the integer convolution α*M equals 61dZ. For every prime q dividing the right scalar and admitting α as a unit in the corresponding ring, cancel α modulo q. All coefficients of M are divisible by q. Divide the entire integer equality by q, including the convolution on the left. Repeat for the next factor, even the same q. This works with a list of good prime factors. At the end M=61dA* and α*A*=Z over the integers. When 61d is a unit in the base field, A is the image of A*. Then H=61A*+J is RN(X/d) and A*=RN(H/61), with ties toward positive infinity.

## Which multipliers?

For a power-of-two carrier of size ≥4 and a prime d equal to 5 modulo 8, [F3239](../Akita/PackedDivision.lean) works with K²<d. The small factor 61 uses [F3198](../Akita/WeakDivision.lean) with square root 11 of −1 and a further bound of four on each coefficient of α. The mass-62 condition alone allows the constant 61, which vanishes modulo 61.

[Akita, Definition 10.22](https://opencryptology.org/2026/1983/text) does not impose that additional bound. The coordinate siblings in the proof of Theorem 10.31 and the use of differences in the proof of Proposition 10.44 motivate retaining the actual signed difference. The [earlier catalogs](../observations/O0186-weak-division.md) have symbols of magnitude at most two. The witness theorem for the selected transcript still has to supply the stated short product with that bound, including setup where relevant. Keep the specific certificate in the [application implication](I0473-weak-checkpoint.md). There is no assumption of a common multiplier on different transcripts.

## Lifting the energy

If |Xᵢ|≤Uᵢ the recovered H has |Hᵢ|≤floor((Uᵢ+floor(d/2))/d). Require the sum of squares of these upper bounds below P. [F3323](../Akita/CubicRead.lean) then identifies the actual energy from its field value. This condition cannot be inferred from the small claimed energy. Check it at the divisor in the certificate, including one maliciously chosen far too small. The energy window, score comparison, prefix carry and all other application tests are still required. Consider a registered update norm, the recovered convolution on A* or a separate filter when these bounds are too large.

[F3718–F3725](../Akita/FactorDirection.lean) and the [axiom audit](../../bench/akita-opening-chain/results/factor-direction/axioms.log) cover the units, repeated division, field-source recovery and the energy test. The list lemma applies to any supplied factors satisfying its hypotheses. The two-factor specialization concerns a large prime and 61.

[The frozen screen](../observations/O0255-factor-direction.md) covers the proposed bounds at the divisors of ten historical trajectories. Keep the vector of registered coordinate bounds, as one maximum is substantially looser. Check the embedding scale separately and re-evaluate with the actual codes and projected updates at each layer. The coefficient premise on extracted multipliers remains essential for the tested small factors.
