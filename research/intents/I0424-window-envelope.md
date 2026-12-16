---
id: I0424
from: [I0001, I0397, I0399, I0400, I0401, I0417, I0421, I0422, I0423, F2674, F2685, F2686, F2687, F2694, F2695, F2696, F2786, F2787, F2791, F2793, F2853, F2857, O0148, E02935, E02936, E02951]
keywords: [Gated DeltaNet, innovation, expiration, moving window, causal lift, stability, omitted prefix, changing precision, Akita]
---

# Does the original causal lift survive a much shorter window?

Yes under the conditions below. The earlier [per-step omission argument](I0417-delta-innovation.md) charges a bound on the discarded prefix at every write. That budget depends strongly on W. Instead carry a mathematical comparison with an unexpired state using the realized rounding errors from the proposed proof. Reapply [the jump argument](I0401-delta-forgetting.md) to the normalized state during causal induction.

## Matched trajectory

Work on one value channel. Denote its value code by v, gate by b in [0,1], key by k with squared norm at most one and innovation precision by g≥1. Use exponent jumps and the positive clock P=2ⁿs of [I0399](I0399-delta-clock.md). The letters p and H of [I0423](I0423-window-radix.md) are the window power 2^W and the minimum mantissa. Use W≥5 and s in [H,2H]. Let X be the normalized full prefix of all supplied writes at the previous clock. The normalized expired term r leaves the correct previous window X−r. The next attenuation is a=P_old/P_new. Write t for the expired prefix at the new time. It equals c times some already checked full prefix or is zero. At the initial step set X=r=0 and use the initial clock.

    z = aX−t,    m = ⟨k,z⟩,    u = RN(gv−m),    X′ = aX + kb u.

The proof claims the quotient u and the post-write query RN(⟨q,X′−t⟩). Require ‖q‖≤1. As in [I0400](I0400-delta-lift.md) require the independently bounded quotient, divisor at most 2⁴⁰, exact field congruence and centered remainder for each rational. F2856 is one way to obtain the checked relation.

## Why the induction closes

Set M=4800000 and A=M H/(2^W s), using A′ at the next step. The following invariant concerns the full prefix, the deletion and one unexpired comparison vector Y.

    ‖X‖ ≤ M,    ‖r‖ ≤ A,    ‖X−r−Y‖ ≤ 3A,    ‖Y‖² ≤ (4097g)² S.

Start Y and S at zero. Use S′=a²S+b. Assume g²(1+a²S)≤2²⁰ at every step, which implies g²S′≤2²⁰. The gate mass conditions of F2791 or F2793 are sufficient when their hypotheses hold. No empirical gate limit is assumed.

1. By F2871–F2873, A′≤150000 and |c|M≤A′ for any expired prefix. Since its index is already covered, ‖t‖≤A′. Without an exponent jump the cutoff is unchanged, t=ar and aA=A′. With a jump, 2aA≤A′. Thus ‖z−aY‖≤3A′. For the jump case use 3aA+aA+A′≤3A′. This argument uses no property of the current u.
2. With |v|≤4096, Cauchy and (x−y)²≤2(x²+y²) give |gv−⟨k,aY⟩|≤√2·4097·1024≤5950000. The deletion allowance adds at most 450000. F2687 now lifts the actual innovation congruence at 2⁶⁴−59.
3. Let f=b(u+m). The lifted rounding gives |u+m|≤4097g. Both X′−t and Y′ are the same rank-one map write(w,k,b,f)=w+k(f−b⟨k,w⟩) applied to z and aY. Nonexpansion preserves the 3A′ error. F2674 charges at most (4097g)²b for Y, including b=0.
4. The unexpired state has norm at most 4097·1024. The live state adds 3A′. Adding back t gives ‖X′‖≤4097·1024+4·150000<M. The live directional query is also inside the lifting box.

[F2863–F2873](../Akita/WindowEnvelope.lean) and [axiom output](../../bench/akita-opening-chain/results/window-envelope/axioms.log) include the strong induction over claimed writes. The unexpired vector is an existential witness in the mathematical argument. It needs no prover commitment. The actual clock rule, cutoffs, products, input and norm bounds, gate mass, denominators and all proof bindings still need enforcement.

This range theorem allows smaller W without reducing g merely because the old omission budget fails. A smaller W also permits a finer s under the fixed divisor constraint. The theorem gives no claim that any particular allocation preserves real model behavior.
