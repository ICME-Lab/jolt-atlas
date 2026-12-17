---
id: I0437
from: [I0001, I0154, I0216, I0286, I0289, I0342, I0432, I0434, I0436, F0534, F1811, F2011, F2390, F2392, E03051, E03052, E03053]
keywords: [independent poles, rational function, fraction tree, shared bottom, weighted reduction, rank one, direct gap, Akita]
---

# Can a single rational sum replace both occurrence trees?

Keep the integer procedure unchanged. [I0216](I0216-two-points.md) keeps both independently sampled reciprocal probes alive until a shared bottom transition. Instead mix the probes at the start. This trades most of one tree for a quadratic calculation on the true addresses. An application with a single weighted histogram as in [I0436](I0436-virtual-mass.md) supplies both right-hand sides.

## Fix the table first

Let gᵢ be the actual field key of a slot and μᵢ its weight. Keep zero weight and a fixed zero key for each unused slot. Once the occurrence function and the late table C are fixed, draw a,b,t independently and uniformly in the challenge field of size q. Put c=a+t(b−a). Reject a pole on any key or on the table. On either side replace the two kernels by

    K(g,μ) = (c−g) μ / ((a−g)(b−g))
           = μ/(b−g) + t (μ/(a−g) − μ/(b−g)).

Even a=b works. Given a,b for which at least one uncombined equation fails, at most one t can cancel the error. For N slots and B dictionary entries the [fixed histogram bound](I0286-affine-lookup.md) becomes at most 1/q + (N+B−1)²/q². F2975–F2978 prove this for a false weighted histogram, including repeated addresses. Sample t once across all blocks for one table. A prover allowed to choose C after t,a,b would not face the same test. Membership, earlier randomization, reduction checks, PCS assumptions and noninteractive conversion still require their own arguments.

## One additional product

Build the ordinary [fraction tree](I0289-projected-fractions.md) on a numerator N=(c−g)μ and denominator D=(a−g)(b−g). At the bottom, after receiving both components of the sibling pair, sample ρ freshly. Subtract the same constant from the projected claim and both projected siblings, since

    N + ρD = (c−g)(μ+ρ(a+b−c−g)) + ρ(a−c)(b−c).

The [paired-key idea](I0342-paired-product.md) yields just one extra weighted product reduction. The prior siblings determine both endpoints of the first quadratic. At the terminal, bind L and R before checking their product. The raw gap read is c−L and the weight read is R−ρ(a+b−c−(c−L)). This uses only that the equality weights sum to one, including when some challenge is zero. Vacant slots contribute the same correction since D=ab there. F2979–F2981 verify the identities. The usual [public contractions](I0433-sink-slots.md) can now supply the same two linear reads. Hidden shifts would require the same combined early read as before.

## Where a speed difference could come from

Use n=4m occurrences and the materialized scalar ledger of F2011. The two-pole control uses 6(n−1) upward products. The mixed version uses 3(n−1)+2n. The control has one extra downward fraction level with n/2 parents, costing 19m−9 products. In the mixed version the extra product descent has n/2 pairs on its first round, and n/2−1 across later rounds. Charge n conversions to build the second operand, four products per first pair and six per later pair. F2982 gives a net excess of m+6 products for the single-tree version under this ledger, before the scalar equations, table and performance effects. This comparison favors the optimized control in equal-cost arithmetic.

The [short-gap alternative](../events.md) can tabulate the honest denominator over the small alphabet once per pair of poles and the affine operand offset once per block. A gap from a small signed alphabet is much cheaper to store and potentially cheaper to multiply than an extension element. Both input operands of the added product can be generated from compact positions on demand, reducing retained arrays during the upper descent. At the first round their differences use only a small signed difference and the difference of two affine weights. The competing control can also regenerate its bottom inputs. Compare like memory policies, including real upper-array retention, byte traffic and all terminal checks. Preserve the original qualifying answer set while changing only the proof.

[Lean identities and conditional risk](../Akita/MixedPoles.lean) and [axioms](../../bench/akita-opening-chain/results/mixed-poles/axioms.log).

The [cubic comparison](I0540-cubic-probe.md) changes both the degree and the field needed for the honest denominator tree. It keeps the two terminal reads and incurs a different conditional error. Use the cached quadratic as one control.

The [independent mixture experiment](../observations/O0251-probe-cost.md) reduced the average occurrence time by 6.29 percent and warm proof time by 2.56 percent, at a small verification cost. Include the additional conditional error before adopting it.
