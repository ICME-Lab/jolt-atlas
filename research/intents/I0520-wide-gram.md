---
id: I0520
from: [I0001, I0010, I0147, I0162, I0170, I0266, I0268, I0362, I0392, I0432, I0443, I0446, I0447, I0449, I0463, I0474, I0481, I0505, I0507, I0508, I0516, I0517, I0518, F0010, F2508, F2509, F3049, F3197, F3410, F3481, O0183, O0213, O0232, O0233, E03274, E03275, E03277, E03660, E03661, E03664, E03665, E03666]
keywords: [wide energy, Gram matrix, residual fusion, normalized skip, signed lift, shared quadratic challenge, unrounded numerator, Akita]
---

# Can a short channel Gram recover a 120-bit energy and select the next skip?

A repeated obstruction to [keeping only the normalized row](I0463-curved-cell.md) is the exact choice of its divisor. A [disposable recurrent read](I0449-radius-pivot.md) may give the same output over many adjacent divisors. Decoding the skip as dH makes that ambiguity observable in all later layers. Reopen the question with the [recomposed word filter](I0516-centered-lanes.md) and a second use of [the quadratic state bound](I0362-quadratic-state.md).

## One transition

Fix all integers of the model, a positive target radius R, a nonnegative stabilizer energy E and an increasing list of admissible positive divisors. At the first stage take the authenticated embedding in fine units. Thereafter let X=Y+N where Y is the previous decoded skip and N is the current raw update in the same units. Use the least d for which

    Σ Xⱼ² + E ≤ (dR)².

Take Hⱼ=floor((Xⱼ+floor(d/2))/d) and decode dH for the next skip. This rounding is part of the numerical model. Alternatively pass the entire X through at the cost of extra reads of previous digits. Declaring a first and last admissible divisor, a tie convention and an explicit out-of-domain path is essential. The E term can be an integer squared scale without an integer square root.

For example set B=65536. Use a divisor A+C(M−1) with A=B or B², 0<C≤A and 1≤M≤B. By the [interval image](I0268-interval-stride.md) the remainder is exactly covered by

    r = C h + m a + l,     0≤h<M,     0≤a,l<B,

where m=0 or B respectively and the middle word disappears when m=0. Use l as a virtual range address computed from X, dH and the other digits. The field element at that address is fixed by all those inputs before the check. A common projection of l must be reduced to the same authenticated sources. Constraining the multiset while using a different l in the energy would be unsound. Overlap between digit representations is harmless because the recombination is fixed.

## Lift in the correct order

Make columns U=(H,h,a,l,1,Hprev) across 1024 channels. Use zero padding or omit unused roles. Require the true values of every column to be bounded before the energy lift. For H and Hprev use the preliminary |Uᵢⱼ|<2²⁷, for the digits use their individual memberships. Require these bounds on the same physical elements as in all other checks. Then use the following checks.

1. Bind the symmetric channel Gram G=UUᵀ with diagonal entries in [0,2⁵⁶] and all entries of absolute value at most 2⁵⁶. First lift each diagonal by [F3410](../Akita/EnergyGuard.lean). Twice the absolute value of each true cross term is at most the sum of the two true diagonals. Lift each signed cross term now. A simple product of the two preliminary caps could be too large for a signed lift.
2. In ordinary integers form X*=dH+Ch+ma+l−floor(d/2) and N*=X*−Y by their coefficient vectors against U. Compute both energies by exact quadratic forms in G. The reader needs no individual channel. With k=floor(√Σ(N*ⱼ)²) and independently certified true bounds |Nⱼ|≤Cⱼ require Cⱼ+k<P. The field equation N=N* then gives equality in integers at every channel. This avoids any circular assumption about the width of X. When a row fails the sufficient test use a stronger certificate for the same arithmetic.
3. Test the two adjacent thresholds for the recovered energy of X*, including the bottom endpoint. A passing divisor is unique even if H is constant over an arbitrarily long plateau. The digit intervals give the unique signed rounding of each component. Feed the same H and d into the next transition.

The [checked statements](../Akita/WideGram.lean) F3490 and F3494–F3497 cover the quadratic identity, the signed lift, arbitrary integer energies, update equality and scale uniqueness. [Axiom inspection](../../bench/akita-opening-chain/results/wide-gram/axioms.log). Establishing the required update bounds, range memberships, shared model reads and filter is a separate proof obligation. The field check is modulo P=2⁶⁴−59. For wider rows split the diagonal lift or strengthen the preliminary cap first.

## One mixed square for every row

Fix the claimed entries and source columns before sampling independent full-product challenges b over roles and w over rows. Check

    Σₜ wₜ bᵀGₜb = Σₜ wₜ Σⱼ (Σᵢ bᵢ Uₜᵢⱼ)².

Reuse b for every row and both axes. [F3491–F3493](../Akita/WideGram.lean) embed each reported matrix as panels (Gᵢ,eᵢ) in the old dot form. [F2508](../Akita/QuadraticState.lean) gives collision at most 2/Q on one fixed differing symmetric row over an odd field of size Q. Even drawing from an alphabet with pairwise unit differences works with Q its cardinality and 2 a unit. Outside equality of the entire vector of responses the independent row mixture costs at most 1/Q by [F0010](../Akita/Fold.lean). This gives 3/Q for the ideal test. It excludes sumcheck, opening, filter, bad registration, rejection and Fiat–Shamir effects. An extension field used for challenges needs an injective embedding of the base field.

Reuse the [time contraction](I0518-lane-gram.md) only after accounting for the coefficients of each role. Unlike a single column energy, the mixed column can already be extension-valued. Expanding before time contraction introduces all role pairs. There is a separate read of the previous stage and possibly a permutation of its time axis. The idea saves checks but can move substantial work into these terminals.

## What to price next

Even before padding, six columns give 21 upper triangle entries per row. At 57×1001 rows, eight bytes per entry alone would cost 9585576 bytes. Omit publicly known moments, use tighter signed ranges or replace this full certificate with the discrete quadratic envelope in E03664. Also compare a conditional no-wrap bound using only the energy of dH−Y and d/2. Check the cost of register changes to use H as a common normalized input. Compare exact gain multiplication with a one-word rounded weight representation, retaining the tied output diagonal. Arithmetic quality and actual opening cost can reverse the ranking. This construction may also apply to the [raw head](I0474-raw-head.md) and [wide recurrent read](I0446-radius-crossing.md) where the cost of a second divisibility witness or pivot differs.

The [discrete score](I0521-discrete-radius.md) replaces the upper triangle with two short scalar moments plus an occasional lower witness. [Frozen updates](../observations/O0234-discrete-radius.md) show that the divisor can differ from the exact-energy control. Keep the latter for situations where the model must use the true energy.
