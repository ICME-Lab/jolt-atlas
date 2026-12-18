---
id: I0707
from: [I0001, I0522, I0608, I0684, I0685, I0695, I0705, I0706, F3039, F4755, F4756, F4758, F4773, F4774, F4778, F4781, F5142, F5166, E05009, E05027, E05028]
keywords: [relative distortion, ceiling, nearest code, integer normalization, sharp constant, squared error, grid spacing]
---

# Does the integer ceiling give up the sharp relative guarantee?

Compare the direction at a trial d above the rational optimum p/q with the best integer approximation to the same real target X/a, a=‖X‖/R. [I0685](I0685-ratio-distortion.md) proves a sharp relative bound for the original optimizer. The change of scale in [I0705](I0705-ceiling-direction.md) can move every nearest cell, so an estimate proportional to the number of changed words would be weak.

Try separating an approach to the real divisor from a possible overshoot. Let Δ bound d−p/q. Look for a condition on Δ, d, R and the RMS resolution b that retains the earlier factor exactly. Include zero loss, the endpoint ties and a sharp family at the intended dimension.


## The two regimes

Write D(z)=R²+‖z‖² and e(z)=‖X/a−z‖². Let y maximize 2⟨X,y⟩/D(y) at value p/q, using the canonical tie choice. Put h=round(X/d) with ties upward and p/q≤d≤p/q+Δ.

* If d≤a, [F5167–F5169](../Akita/RayApproach.lean) compare the two supporting lines to get D(h)≤D(y) and a e(h)+(a−d)(D(y)−D(h))≤a e(y). There is no step size restriction on this side.
* If d>a, p/q≤a gives d−a≤Δ. Write U=2RΔ. On each coordinate the error A of h satisfies 2dA≤d+U. If the competing integer differs, its error B satisfies A+B≥1. Thus (d−U)A≤(d+U)B when U≤d. [F5170–F5173](../Akita/SeparatedLoss.lean) square and sum. Separation, the local error bound and positivity are the only inputs to this last comparison.
* For positive integer b with R²=n b², the condition U(4b²+1)≤bd suffices for (4b²−2b+1)e(h)≤(4b²+2b+1)e(z) for every integer z by [F5174–F5175](../Akita/CeilingLoss.lean). The statement includes e(z)=0. There is no division by either loss.

## Actual packet and tightness

For n=1024, R=8192 and b=256 the sufficient condition becomes d≥16777280Δ. This even permits Δ=42 throughout the earlier divisor band. For Δ=1, [F5176](../Akita/CeilingLoss.lean) proves the relative factor 262657/261633 for every accepted row above the threshold with a certified optimum. All plan, source and group hypotheses of [I0706](I0706-pooled-guard.md) still apply.

[The replication argument](../Akita/TiedReplica.lean) starts with two entries 256 and two 257, takes 256 copies of each, and uses Xᵢ=C(2hᵢ−1). At d=2C ties go upward. [F5180](../Akita/TiedPacket.lean) supplies a complete accepted singleton packet at every even d in the supported range above the threshold, under any valid plan. The vector h−1 minimizes the real squared error among integer vectors and attains equality with positive loss. This prevents a smaller uniform constant on that domain. It leaves room for better bounds on restricted inputs, alternative tie rules or a differently selected trial.

The result concerns a single normalization against a real target. It does not bound a sequence of nonlinear transformations, next-token quality or runtime.
