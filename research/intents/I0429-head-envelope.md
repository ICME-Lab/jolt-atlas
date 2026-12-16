---
id: I0429
from: [I0001, I0392, I0406, I0418, I0425, I0428, F1114, F2863, F2880, F2882, F2885, F2914, F2915, F2916, F2922, O0146, O0152, O0155, E02980, E02987, E02988]
keywords: [head envelope, shared energy, RMSNorm, coefficient fit, rounding error, Pareto frontier, unrotated gain]
---

# Can the whole head choose its factors against a single rounding budget?

The [coordinate certificate](I0428-plain-gains.md) bounds the size of each normalized input. Its sum lets every component take the maximum value at once. A Qwen3.5 or Qwen4 ordinary head has 192 unrotated entries but shares the [root](I0425-head-budget.md) across all 256.

Let h=1023, x and y be the two divided unrotated input vectors multiplied by h, absorbing the gain signs. The omitted rotated channels have nonnegative energy. The floor root r satisfies 16S+4295 < (r+1)² and each divisor is at least 256r. Both scaled vectors are in the Euclidean unit ball by F2924. Write P for the ideal positive coefficient products using those same denominators. Let p and q be integer magnitudes from 0 through C. Write a and b for final rounding errors of magnitude at most 1/2. Put

    t = maxᵢ |pᵢ qᵢ − Pᵢ|
    A = Σᵢ (pᵢ² + qᵢ²)
    L = √(A/2).

F2925–F2927 bound the absolute difference between Σ(pᵢ xᵢ + h aᵢ)(qᵢ yᵢ + h bᵢ) and ΣPᵢ xᵢ yᵢ by t+hL+d h²/4, with d the unrotated width. The diagonal defect costs t by Cauchy. For the two linear terms use (‖p‖+‖q‖)/2 ≤ L. The last term covers both output rounds together. For the direct shifts of eight bits on each side, γ=n/256, multiply this bound by 256/(n² h²) to get exponent units. This charges the same final rounds as the scalar objective. It leaves changes in the root, rotations, subsequent attention, downstream layers and output sampling open.

## A finite exact optimizer for this bound

Discard the common d h²/4. Get a feasible upper bound U on t+hL from the scalar fit. Take s=⌊√ΣPᵢ⌋. The identity (p−q)²=p²+q²−2pq gives L²≥s²−dt. For s>hd every potential optimum satisfies

    t ≤ T = ⌈(U−hs)s/(s−hd)⌉
    |pᵢ−qᵢ| ≤ R = ⌊√(2((U/h)²−s²+dT))⌋.

F2928–F2930 justify these cuts. At s≤hd the cuts may be omitted. For each coordinate order x≤y and let l=max(0,⌈Pᵢ−T⌉), u=⌊Pᵢ+T⌋. A positive x lies between max(1,⌊√l⌋−R) and min(C,⌊√u⌋). Test y from max(x,⌈l/x⌉) through min(x+R,C,⌊u/x⌋,max(x,⌈Pᵢ/x⌉)). Larger y cannot improve either error or energy at fixed x. Include (0,0) when l=0.

Keep only strictly decreasing energies in each coordinate list sorted by absolute error. Sweep the union of attainable errors, maintaining the minimum energy in every list at or below the current threshold. F2931 proves dominance for a given threshold. Every global competitor attains its maximum error at a coordinate. Thus the best sweep value attains the optimum. For rational Pᵢ=Nᵢ/D compare a new error numerator E and energy A to an earlier e≤E and energy a. Put Δ=E−e and J=(D h)². The new value strictly improves if and only if r=J(a−A)−2Δ² is positive and r²>8Δ² J A. This follows by squaring nonnegative sides twice. The comparison requires only integers.

The [Lean statements](../Akita/HeadEnvelope.lean) and [axiom report](../../bench/akita-opening-chain/results/head-envelope/axioms.log) cover the real inequalities, including the cut and dominance rules. Check enumeration, arithmetic and finite coverage separately. A looser envelope may still predict quite different choices from actual rounded scores. Compare both before committing to an optimizer.
