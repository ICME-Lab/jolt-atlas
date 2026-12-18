---
id: I0689
from: [I0278, I0545, I0608, I0619, I0673, I0686, I0687, I0688, F1880, F1881, F2229, F3669, F4091, F4208, F4804, F4805, F4810, F4811, E04863, E04865, E04867, E04868, E04869]
keywords: [ternary matrix, signed accumulator, live count, half ties, exact bit width, quadratic chord, integer allocation, support threshold]
---

# Can the same scalar test decide every ternary accumulator?

Consider a ternary column w on a unit-step normalized row, target P/Q>0, with arithmetic from zero in [−M,M−1]. Let d count nonzeros. [The subset criterion](I0688-ratio-support.md) still requires maximizations. Can they be eliminated for the whole matrix, including sparse columns and empty supports?

Choose k≥1 with (k−1)QM≤P≤kQM independently of the column. Test the scalar

    V(d)=Q k(2M−(k+1)d)−P.

The conjecture is that V>0 is safe, V<0 is unsafe, and V=0 requires at least one negative weight. Ask when choosing the direction of signed half ties can actually save an accumulator bit, especially for powers of two.

## Exact answer

[The mask bound and its witness](../Akita/TriangleMask.lean) price a requested mass M on a support of size d. At any integer j≥1 the required triangular cost is at least j(2M−(j+1)d). At d>0 set j=⌊M/d⌋, r=M−dj. Fill r positions with j+1 and the others with j. This attains the chord, including the zero cost at j=0. The [interval split](../Akita/DirectionCover.lean) originally used to pack normalization digits supplies this partition.

Write Vⱼ for the excess using j. [F4816–F4818](../Akita/TrianglePrice.lean) prove the common choice of k suffices. For all positive j,

    j(j+1)Vₖ−k(k+1)Vⱼ=(j−k)(2QkjM−(k+j+1)P)≥0.

Thus Vₖ detects both positive and nonnegative excess at the best chord. The empty support has positive excess.

[The signed criterion](../Akita/TernaryLimit.lean) is precisely the conjecture. For the strict cost test use all live entries at M. At the same M, removing one live entry increases V by Qk(k+1). The closed test on positive entries therefore passes at V=0 exactly when a negative coefficient is present. The closed test on negative entries allows mass M and only excludes M+1, increasing the excess by at least 2Qk.

[At P=tQM](../Akita/TernaryDyadic.lean), t≥1 integer, choose k=t+1. Then V=Q(k+1)(M−kd). For M=2ʳ, only t=2ˢ−1 and d=2ʳ⁻ˢ for some 1≤s≤r can be sensitive to signs. In particular positive even t eliminates this case. Flipping a registered tie convention on a coordinate amounts to changing its input and output signs together. On the full input domain the criterion then acts on the effective column after the sign flip.

## Practical limits

[The arithmetic survey](../observations/O0366-ternary-limit.md) compares with a coordinate box and with the stronger energy bound already available. At high RMS resolution the latter often predicts exactly the same binary width. The benefit is most visible at low resolution or at a specified integer threshold near a transition. Signed-column tests do not supply new semantics for a downstream nonlinearity, per-tile bias, saturation or unverified reduction schedule.
