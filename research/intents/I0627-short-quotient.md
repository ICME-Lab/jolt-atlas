---
id: I0627
from: [I0001, I0053, I0477, I0485, I0486, I0614, I0615, I0618, I0621, O0321, O0324, O0328, O0330, O0334, F0058, F4176, F4177, F4178, F4179, F4181, F4202, F4204, E04473, E04477, E04478, E04479]
keywords: [Qwen3-4B-Instruct-2507, Qwen3.5-0.8B, vocabulary projection, parity, auxiliary weight, half integer, exact ranking, signed quotient, Cauchy bound]
---

# Can both sides of a coarse comparison be short without changing any inference?

The [signed gap price](../observations/O0328-gap-tails.md) still produces thousands of ambiguous edges on some 4B directions. Keep the exact integer model and both tied uses of W. Use a separate linear projection solely as a sufficient condition for all the ordinary comparisons. Every named leader and negative outsider still uses the exact W and Y. Altering their scores or the required answer is outside this question.

## Move parity to the short query

At step s round Y/s coordinatewise. If the sum is odd, move one coordinate with largest absolute residual r to the adjacent integer on the opposite side. For n≥4 and r≤s/2 the change still permits the [old norm and distance bounds](I0615-tied-scale.md).

    4((n−1)r²+(s−r)²)−ns² = (s−2r)((4−n)s−2nr) ≤ 0.

The earlier [head construction](I0477-norm-lattice.md) uses an even sum on registered vectors to recover a large norm. Here an even C permits a half-integral row. Write Vᵢ = floor(Wᵢ/2) and Pᵢ = Wᵢ mod 2, both componentwise. The odd row Aᵢ=2Vᵢ+1 satisfies Wᵢ−Aᵢ=Pᵢ−1 with each entry −1 or 0. Its product Jᵢ=Aᵢ·C/2 is integral. This offers a second registration option with a quotient and a parity bit. Account for the separate physical sources and both reads. The total logical bits alone cannot price Akita.

## Common threshold and a single variable row term

Suppose ‖Wᵢ‖≤2Bᵢ, ‖Wᵢ−Aᵢ‖≤D, ‖C‖≤m and ‖Y−sC‖≤se. Use D=ceil√n for the odd row. In a control take Aᵢ=2Vᵢ with the same scale and bound its residual norm separately. Then

    |Wᵢ·Y−s Aᵢ·C| ≤ s(2eBᵢ + mD)
    F = floor((T−smD)/(2s))
    zᵢ = L−eBᵢ−Jᵢ,    min(F,0) ≤ L ≤ F.

T is the raw threshold immediately below the last leader's rounded score bin. A nonnegative zᵢ suffices, including for ties that would win on a lower ID. Keep the [lowered ceiling](I0618-lower-ceiling.md) available. Force twice the low-word equation using the known signed high displacement. A short integer lift makes a nonintegral Jᵢ impossible even for an arbitrary committed C. No extra public sum of C is needed. Its two already authenticated moments suffice for the error certificate. The floor and the offset need only one time-dependent and one row-dependent coefficient.

## A centered quotient with a common residue

For the odd arm the bound D is conservative. To actually get both signs at unit magnitude set Hᵢ=4Vᵢ+1. Then 2Wᵢ−Hᵢ=2Pᵢ−1 has squared norm n. Let c=(Σ C) mod 4. Any integer C is allowed. This common two-bit value per prediction suffices for every row. Put d=2 and Aᵢ=Hᵢ for the centered variant, or d=1 and c=0 for the half-unit test.

    ‖dWᵢ−Aᵢ‖ ≤ D
    |d Wᵢ·Y − s Aᵢ·C| ≤ s(2deBᵢ+mD)
    F = floor((dT−s(mD+c))/(2ds))
    2d zᵢ = 2d(L−eBᵢ)−Aᵢ·C+c.

For d=2 this reduces the residual allowance in original units by half relative to the worst-case odd arm. An inconsistent c cannot help the inequality. Its contribution cancels between F and the range identity. The identity still must lift to integers, including for negative displacements. In both variants the matrix calculation can use the same quotient V. A term proportional to the column sum of C may enter the existing linear read. No additional constraint that C be nearest enters verification.

## Decision

Compare the old grid, halved integer weights, odd weights and per-row choices on the same fixed directions, including the cheap step and an independent finite search. Inspect both tails, separately charged exact comparisons, shift sizes, the maximum norm and extra registration costs. Negative results are informative. Even at identical s the coarsened row changes the sufficient predicate and may require many more exact checks. Test across 4B and 0.8B and retain the 0.6B live directions as controls. No packet or device timing follows from list lengths.
