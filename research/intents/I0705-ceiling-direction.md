---
id: I0705
from: [I0001, I0521, I0522, I0525, I0620, I0657, I0684, I0685, I0695, I0702, I0703, I0704, F3039, F3502, F3503, F3508, F4754, F4755, F4756, F4761, F5113, F5124, E04994, E04997, E05008, E05009]
keywords: [first integer divisor, ceiling, fractional optimum, predecessor, boundary correction, clipped quotient, virtual low, integer normalization]
---

# Can a single fixed quotient handle every boundary change?

The [discrete radius](I0521-discrete-radius.md) checks two scales. Its correction can be sparse but there is no input-independent reason that the sparse representation must fit. The [rational optimum](I0684-ratio-direction.md) uses a single scale yet requires a more involved decoder for exact fractional cells. Try the ceiling of the rational optimum. This changes the normalized output and must be assessed separately.

For a nonzero integer vector X and R>0 put

    G(z,t) = 2⟨X,z⟩ − t(R²+‖z‖²).

Take 0<a<d. Let h be nearest to X/d with ties toward positive infinity. Require G(h,d)≤0 and G(k,a)>0 for some integer k. With a=d−1, ask whether all accepted rows and exactly the intended outputs can be obtained with two full 16-bit addresses and a virtual low using the [longer last group](I0703-longer-corner.md). Include signed ties, arbitrary jump counts and the extra corner in the question. Keep the proof over integers distinct from verification of field equations.

## Integer result

[Theorem F5143](../Akita/TernaryRow.lean) works with every d from 109222 through 3340646626 and every integer 1≤R≤10922. Fix c,r as in [F5113](../Akita/LongerInterval.lean) independently of X. Take any nonzero finite integer vector X. Let p/q be its unique optimal scale as in [I0684](I0684-ratio-direction.md). An accepted encoding of output h exists exactly when

    (d−1)q < p ≤ dq,    hᵢ = rn(Xᵢ/d).

The rational optimizer itself is only used in the theorem. The reader needs neither p and q nor the optimizing code. Both width endpoints are included. On the earlier band 720995226 ≤ p/q < 805224406 one needs the upper integer 805224406 as well. A zero vector would need a separate rule. Extra fixed coordinates to model a stabilizer are part of the vector and its dimension.

For a 16-bit word t define f(t)=min(⌊t/3⌋,21844). On addresses s,u per coordinate compute

    h = f(s)−10922,   k = s−32767−2h,
    l = X+⌊d/2⌋−dh+(3r−c)f(u)−ru.

Require l to be a 16-bit word. By [F5136–F5138](../Akita/TernaryCell.lean) this last condition is an exact nearest-cell test after projecting out u. For any pair with |h|≤10922 and |k−h|≤1 choose s=2h+k+32767. Address 65535 also permits k−h=2 at h=10922. This can pass only as an ordinary existential lower witness.

## Why no sparse directory is needed

By [F5125–F5129](../Akita/RatioBracket.lean), G(h,d)≤0 upper bounds every competitor at d. A positive value G(k,a) at a lower trial a suffices for p/q>a. Conversely the canonical nearest vectors at the two scales always witness this bracket. An axis test gives |hᵢ|≤R. The two nonnegative comparison slacks sum to less than (d−a)(R²+‖k‖²).

For 0<a≤d and H≥0, [F5133](../Akita/SharpJump.lean) gives the exact scalar condition

    ∀x, |rn(x/d)|≤H → |rn(x/a)−rn(x/d)|≤J
        iff  (d−a)(2H+1)≤2aJ.

The [old signed threshold](../Akita/RadiusSearch.lean) turns the radius H into the first d(2H+1) indices in the order 0,−1,1,−2,2,… . Testing the last index proves necessity. At a=d−1 take J=1. This handles any number of simultaneous changes. Scalar sharpness need not imply sharpness on the subset satisfying both row scores.

The fixed function count concerns the per-coordinate decoder. It excludes evaluation of the two quadratic scores, enforcing word membership, authenticating the source, opening the table and any cost of producing a witness. The new inference rule can change outputs. Neither speed nor model quality follows from the integer equivalence.
