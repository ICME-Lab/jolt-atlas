---
id: I0521
from: [I0001, I0147, I0266, I0268, I0393, I0432, I0435, I0446, I0447, I0448, I0449, I0463, I0505, I0508, I0516, I0517, I0520, F0544, F1749, F2659, F3039, F3197, F3410, F3490, F3494, F3496, F3497, O0183, O0213, O0230, O0231, E03274, E03275, E03277, E03660, E03664, E03666, E03667, E03668, E03669, E03670, E03671, E03672, E03673]
keywords: [discrete quadratic envelope, normalized skip, mixed moment, RMSNorm, integer radius, adaptive divisor, signed residual, Akita]
---

# Can two moments select a normalized row even when its raw energy needs 112 bits?

The [full Gram](I0520-wide-gram.md) solves the ambiguity in the public scale at a high communication cost. Choose a different integer procedure. Require one nearest vector and one strict inequality at the previous divisor. This question concerns freedom in the numerical model under [a quality comparison](I0432-quality-time.md). Use exact verification throughout.

## A maximized score

Let X contain 1024 signed integers, E≥0 an integer stabilizer energy, R>0 an integer radius. At each admissible positive integer d take H=RN(X/d), with half ties toward positive infinity. Define

    V(d,h) = ‖X‖²+E−d²R²−‖X−dh‖²
           = 2d⟨X,h⟩−d²(‖h‖²+R²)+E.
    L(d) = V(d,H).

Nearest H attains the maximum over all integer h. For every fixed h the value V(d,h)/d strictly decreases with d. Select the first admissible d at which L(d)≤0. A first endpoint needs only this inequality. At any other d with immediate predecessor a require a witness with V(a,h)>0. This excludes all smaller divisors. Conversely the nearest code at a always suffices when d is the first passing divisor. The adjacent order must be verified. Fix a valid top endpoint for the intended domain or treat a missing endpoint as a coverage failure.

For S=‖H‖² and M=⟨H,X−dH⟩ one has

    V(t,H) = 2t(dS+M)−t²(S+R²)+E.

Usually try H at both d and a. When the lower test fails, send an integer correction J and add

    V(a,H+J)−V(a,H) = a(2⟨X−aH,J⟩−a‖J‖²).

Only strict positivity is needed. The correction must have integer entries. Bind the correction support, its signs and the additional moment, including its signed lift. For a public sparse J one can retrieve the indicated entries or reduce them with one additional direction. If sending a single signed inner product check its absolute bound via (d/2+(d−a)⌊√S⌋)‖J‖₁. Do not ignore rare failures. Even a vector with a single nonzero entry can require J. See [F3498–F3503 and F3508](../Akita/DiscreteRadius.lean).

## Integer recovery

Bind d, the short columns, the virtual update expression, all moment claims and any correction before using a random mixture. First bound the whole H by the [centered filter](I0516-centered-lanes.md), lift S by [F3410](../Akita/EnergyGuard.lean) and require d²S≤2¹¹⁶ with d≤2⁴⁸. Use [the interval digits](I0520-wide-gram.md) to define an integer r in [0,d) and X*=dH+r−floor(d/2) at every coordinate. This construction initially needs only equality to the authenticated X in the field.

Suppose X=Y+N with integer |Y|≤2⁵⁹ from the previous row and |N|≤2⁶³ from the authenticated update. [F3507](../Akita/DiscreteRadius.lean) gives X*=Y+N exactly and |dH|≤2⁵⁸, |X*|≤2⁵⁹. The induction therefore works for either decoded dH or exact X as next skip. At the first row bind the embedding directly. The interval establishes H=RN(X/d). The squared error is at most 256d², so Cauchy gives

    M² ≤ 256d²S ≤ 2¹²⁴.

Require |M|≤2⁶² and test the field equation for M. This lifts by F3506. The nominal capacities 2⁵⁶ for S and 2⁶² for |M| suffice for two ordinary field words. Add d and any corrections. The two scalar checks can share a mixed sum of H·X and H² with adjusted row coefficients. A second use of X in the range proof requires a shared terminal or another charged projection. Model and update bounds, authenticated digits, support filters, field sumchecks, rejection and Akita extraction are distinct obligations. The [axiom audit](../../bench/akita-opening-chain/results/discrete-radius/axioms.log) covers the integer statements.

## Distance and possible use

When there is a predecessor the selected d satisfies

    a²R² < ‖X‖²+E ≤ d²(R²+256).

This is an immediate bracket on the normalized radius. Coordinate rounding costs at most 16 in Euclidean length at width 1024. A fine enough ladder therefore permits a small direction error. The exact-energy procedure and this one can still choose different d and different H, with consequences for later inference.

For [r20](I0435-common-mass.md) consider carrying Q10 residual units scaled by D=2³², E=4295D²/4, adding O before its final rounding and adding the Q12 Down accumulator times 2²⁰. An exact skip lets X at any stage be the prefix sum of all preceding updates plus the embedding. A public reverse sum of stage weights can project all X values with one common channel direction. Compare this to decoding dH and reading the immediate predecessor. Check the effect of gain folding on the Q/K/V, Gate, Up and tied vocabulary projections. An accurate normalization alone cannot establish the quality of the changed network.

On [all ten archived histories](../observations/O0234-discrete-radius.md) the exact prefix substantially reduces drift. It avoids another read of the previous code. The wide rows still need a cheap upper digit and a joint projection of the prefix. Test the quality of a trajectory recomputing every update before choosing the carry.

The [trimmed ladder](I0522-radius-ladder.md) gives at most two internal candidates, one typed high and one ordinary virtual low per coordinate and a bound on the normalized vector. An oversized high digit needs its own decomposition.
