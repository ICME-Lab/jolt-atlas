---
id: I0684
from: [I0001, I0412, I0432, I0446, I0448, I0521, I0522, I0553, I0657, I0658, I0682, I0683, F3039, F3040, F3055, F3057, F3498, F3504, F3508, F3726, F3727, F4734, E04681, E04682, E04683, E04684, E04685, E04686, E04687, E04688, E04832, E04836, E04837, E04838]
keywords: [RMS normalization, fractional programming, discrete direction, nearest integer, angular error, normalization ratio, single scale, mixed moment]
---

# Can a single rational scale certify a normalized integer vector?

[The earlier discrete envelope](I0521-discrete-radius.md) certifies a nearest vector at the first accepted integer divisor. A predecessor and possibly a correction are then needed to show that every smaller allowed divisor fails. Reopen the scale and the rounding rule together.

For a nonzero integer row X, choose a positive integer target radius R and maximize

    d(h) = N(h)/D(h),   N(h)=2⟨X,h⟩,   D(h)=R²+‖h‖²

over all integer vectors. Use the maximizing scale d with componentwise nearest integer rounding of X/d, ties toward positive infinity. Additional fixed coordinates can be included in X when a nonzero stabilizer is needed. Their contribution to the objective and the rounding error is then counted. The proposed direction is a new inference rule. Determine its existence, uniqueness under the tie convention, relation to standard normalization and what must actually be opened or range checked.

[Fractional programming](https://doi.org/10.1287/mnsc.13.7.492) and [the zero-level principle](https://repub.eur.nl/pub/1325/ERS%202004%20033%20LIS.pdf#page=6) motivate the local certificate. [Multibit RaBitQ](https://arxiv.org/pdf/2409.09913#page=5) explores rounded points along a ray for a different directional score. Here the squared norm enters the denominator and a canonical integer output is required. Avoid assuming a bound on the code or the termination of an optimizer.

## Existence and the exact certificate

Take any positive p,q and d=p/q. Check the signed half-open cells

    −p ≤ 2(qXᵢ−phᵢ) < p

and the one equality qN(h)=pD(h). Expanding a square shows that h maximizes qN−pD over all integer vectors. Its value zero proves the global upper bound. The ratio is unique and the tie rule selects the same vector for every representation of that fraction. Other maximizing vectors can exist. See [F4754–F4759](../Akita/RatioDirection.lean).

Maximize first in the finite box |hᵢ|≤R. Trial vectors ±R on one axis give a positive maximum and force |Xᵢ|/d≤R for every i. This reuses the idea of [F3726–F3727](../Akita/CoordinateRadius.lean) without the fixed width or the ladder. The nearest response is inside the box. It cannot improve the ratio there, so it satisfies the equality and is globally certified. [F4760–F4764](../Akita/RatioBox.lean) prove this for every nonzero integer row. A zero row needs its own rule or a fixed nonzero augmentation.

## Error and limits

Write w=X/d, r=‖w‖, S=‖h‖², L=Σ|hᵢ| and n for the number of coordinates. [F4765–F4769](../Akita/RatioAngle.lean) give

    r² = R²+‖w−h‖² ≤ R²+n/4,
    ⟨X,h⟩ > 0,    tan²(angle(X,h)) ≤ n/(4R²),
    |S−R²| ≤ L,    L² ≤ n(R²+L).

The angular result follows from (R²+S)²≥4R²S. For even n and R²=n b² use half b and half −b as h, with X=2h−1 and d=2. The half ties then attain the angular bound. At n=1024 and R=8192 the mass bound gives L≤262656. Half 256 and half 257 with X=2h−1 attain it. This latter example has S=R²+L, so the strict budget of [F4090–F4091](../Akita/SquaredRadius.lean) with a positive external stabilizer would reject it.

The integer proof removes the predecessor and correction at the level of the inference relation. It does not pay for the signed lifts, the coordinate checks or a prover search. In particular q can be as large as D, so directly multiplying every input by q in a field is unjustified without a bound. The angular result is local and makes no prediction about an end-to-end quality metric.
