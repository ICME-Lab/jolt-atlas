---
id: I0706
from: [I0001, I0268, I0500, I0516, I0525, I0620, I0659, I0684, I0695, I0703, I0705, F1749, F3385, F3386, F3410, F3530, F4228, F4507, F4510, F4768, F4769, F5129, F5134, F5143, E05015, E05016, E05017, E05018, E05019]
keywords: [shared energy guard, centered sum, conditional lift, no cancellation, field wrap, normalization, integer ceiling, row grouping]
---

# How many normalization rows can share one energy guard?

The integer equivalence in [I0705](I0705-ceiling-direction.md) leaves the score lift open. A preliminary bound |hᵢ|≤10922 is insufficient by itself. At d near three billion the term d‖h‖² can exceed the proof modulus many times over. [Earlier group energy](I0500-group-energy.md) charged a nonnegative polynomial per coordinate. Can we pool a charge per row whose nonnegativity is initially unknown, subtracting a common floor before taking the sum?

Fix P=2⁶⁴−59, n=1024 and R=8192. Keep both score slacks in the interval [0,65536+4095·65535) with two ordinary words each. Use the upper score first. A sufficiently small energy admits no congruence ambiguity. A hypothetical row below the proposed floor would therefore satisfy the exact score equality and force its energy back above that floor. Once all charges are nonnegative, recover their total and bound each one separately. Pay for a single pair of ordinary words shared across the group. Check the extra address, the predecessor, the affine low and the honest converse.

## Result

[Theorems F5165–F5166](../Akita/CeilingPacket.lean) give arithmetic equivalence at fixed words and after projecting them out. A single guard of two 16-bit range positions covers a group of up to 8153 rows on the whole interval 109222≤d≤3340646626. For 268431361≤d≤3340646626 the same guard covers 8191 rows, including any mixture of divisors from the previous band. These are sufficient group sizes. Each row initially has two more pairs of 16-bit ranges for the signed comparisons. The grouping does not assume a shared scale, a small number of simultaneous jumps, or a particular distribution of the inputs.

Set S=‖h‖², L=Σ|hᵢ|, A=8192², D(k)=A+‖k‖² and write the scores as in I0705. Given a valid stride plan at d, a source with |Xᵢ|≤2⁶² and word addresses s,u, enforce

    lᵢ = Xᵢ+⌊d/2⌋−dhᵢ+(3r−c)f(uᵢ)−ruᵢ  mod P,
    V = −G(h,d)  mod P,    W' = G(k,d−1)−1  mod P.

Require each lᵢ to be a word and 0≤V,W'<268431361. A pair of words represents the latter interval with stride 4095. Integers h,k are derived from s as in I0705. For each row choose a public 0≤t≤2457 with 268431361≤d(t+1). Check one modular sum

    Y = Σ_rows (S−66847232+⌊511t/512⌋)  mod P,    0≤Y<2³².

The range of Y uses stride 65536. [F5156–F5159](../Akita/CeilingGuard.lean) allow mixed offsets when the sum of 524288+⌊511t/512⌋ fits the guard budget.

## Why the shared guard works

1. [F5160](../Akita/CeilingWitness.lean) reconstructs a candidate source from the actual low word. Its absolute value is at most 2⁴⁶ by the nearest cell and the total decoder. The source congruence and its independent bound force the intended representative before either score has been lifted.
2. [F5150–F5151](../Akita/EnergyChord.lean) give |G(h,d)−d(S−A)|≤dL. If the upper score is exact then S−L≤A≤S+L+t. Sum (|hᵢ|−b)(|hᵢ|−b−1)≥0 first at b=256, then at b=255. This gives S≤67371520 and S≥66847232−⌊511t/512⌋. It extends the strict one-sided [F4091](../Akita/SquaredRadius.lean) to both ends without an external stabilizer.
3. At [F5155](../Akita/CeilingEnergy.lean) any charge below 2³² makes the upper score recoverable from its residue, using only the preliminary L≤11184128. In particular a negative charge would be below that threshold, so the integer result of step 2 would contradict negativity. This proves nonnegativity for every row. The sum of all preliminary charge caps is below P. [F5146](../Akita/PooledLift.lean) now recovers the sum and bounds every term by it. Every upper comparison is therefore exact. Conversely the honest charge budgets suffice.
4. For j=k−h and e=X−dh the difference of the two scores is D(k)+Σjᵢ(2eᵢ−djᵢ). The bound |jᵢ|≤2 includes the extra address. Each summand costs at most 6d in absolute value and D(k)≤201860096 after the upper comparison. [F5161–F5163](../Akita/CeilingWitness.lean) lift the remaining equality. Conversely the sum of honest slacks is below D(k) by [F5129](../Akita/RatioBracket.lean), so both ranges suffice.

This counts scalar range positions. It assumes authentication of the source, plans, shared quotient, field equations and memberships. The public scale and source bounds have to be supplied by the surrounding protocol. There is no proof-size, privacy, security-bit or wall-time estimate here.
