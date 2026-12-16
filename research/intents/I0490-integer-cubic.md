---
id: I0490
from: [I0001, I0425, I0432, I0443, I0454, I0457, I0480, I0488, I0489, F3321, F3322, F3328, F3329, F3332, O0175, O0179, O0181, O0201, E03473, E03480, E03481, E03483]
keywords: [integer cubic, SwiGLU, fixed point, channel scale, field-native inference, precision allocation, modular arithmetic]
---

# Can an integer square keep the calibration gain within one field word?

Take the [calibrated channels](I0488-cubic-read.md) with real target U(a+G/2+cG²). Suppose the Gate has the same real scale m on every input coordinate of one hidden channel. The other projections have binary exponents v for Up and w for Down. To use stride 2^k and Q10 outputs set r=k+10−v−w. For a real number z let R(z)=floor(z+1/2). The new registered integers are

    A=R(2^r a),   B=R(2^(r−1)/m),   C=R(2^r c/m²).

The Gate weights are the former effective integer weights multiplied by m/65536 before rounding. Up and Down use factors 2^(v−20) and 2^(w−12) respectively. Round each coefficient once. With integer dots u and g the selected product is u(A+g(B+Cg)). The scale m is not a witness. For nonzero c set m=√(2^r |c|). Then C=sign(c), avoiding a curvature rounding error at the price of a different Gate grid. For c=0 use m=65536 and C=0. Compare with a fixed power-of-two m, which trades off the two errors differently.

For signed retained sum T at the original stride 2³² and selected sum J, the combined numerator is 2^(k−32)T+J for k≥32. Compare ordinary and [modular](I0489-modular-round.md) outputs. For a second control round T and J separately with the original arithmetic on T. This changes the chosen function even when there is no modular change. A narrower interval suffices for J if its scale is small. Certify that interval, the other quotient and the resulting state independently in this version.

[O0202](../observations/O0202-integer-cubic.md) indicates that a calibrated scale matters even at fixed total precision. Joint k=40 has a direct [guarded pair](I0480-guarded-pair.md) implementation, retaining five remainder words per two outputs. The original v16 output uses four. At 1024 selected out of 3072, this changes the nominal work per output from three weighted activation occurrences and two word checks to two weighted occurrences, 2.5 word checks and one cubic channel. Costs of those objects differ. In particular the cubic adds a time reduction, new coefficient reads and different registration. A split at k=46 would cost the original two word checks plus a second division and its output handling. Test the economics before treating that screen as an opportunity for acceleration. The distribution of the true next state with the skip and the exact quality of all the resulting predictions remain unknown.
