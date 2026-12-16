---
id: I0529
from: [I0001, I0147, I0160, I0162, I0170, I0360, I0393, I0436, I0443, I0507, I0516, I0517, I0518, I0521, I0522, I0523, I0525, F0010, F0047, F0792, F0810, F2659, F2969, F3018, F3424, F3471, F3473, F3481, F3500, F3516, F3523, F3530, F3533, F3535, F3536, O0230, O0233, O0234, O0236, E02774, E03277, E03672, E03686, E03715, E03716, E03717, E03718]
keywords: [Akita, exact prefix, common point, mixed Gram, chronological order, transposed residual, affine terminal, suffix sum, centered projection]
---

# Can a single terminal read the entire implicit residual path?

The [fine skip](I0523-folded-prefix.md) supplies Xₛ=E₀+Σ_{l<s} Nₗ at stage s. E₀ is the scaled embedding. Each Nₗ is an integer output matrix product before rounding, possibly with a unit change. Use zero for the unused update after the last stage. The [score test](I0525-score-window.md) and the [residual interval](I0522-radius-ladder.md) both need X. Can they use the same ending without committing X, proving it twice or transmitting one evaluation per stage?

## Keep one chronological point

The [previous permutation](I0517-centered-normalization.md) protected honest responses from the large first column energy of raw X. Here the preliminary filter can act on the normalized H alone when the other digits have their own sound range arguments. At h≤10 the guard gives honest energy ≤32786² per row. With at most 57·1024 rows and a single lane, [F0047](../Akita/Signs.lean) and the threshold 2²⁷−1 give an honest overflow bound below 2⁻¹⁹⁹ for 128 centered tests under their ideal assumptions. This calculation cannot establish a malicious range. For that use the [centered extraction](I0516-centered-lanes.md) first and then [lift the energy](I0525-score-window.md). If a weaker bound on a new plane is needed, account for its energy and its inclusion in the same matrix or price a separate test.

More lanes can reduce challenge traffic even if one suffices statistically. At 128 chronological lanes with 57·1024 rows, 128 independent support bits per index outside the lanes require 7471104 bytes. The responses use 49152 bytes at 24 signed bits plus 128 parity bits. Include the late join, overflow path, all live and padded values, and transcript cost. Varying the physical order across stages would generally make the suffix weights time-dependent. A common order avoids that consequence.

## Project both row tests and all coordinates

Reflect the right-hand ticket g as N−1−g before decomposing it. All three tickets now have coefficient −2 on T=⟨H,X⟩. The reflected ticket is a(S+R²)−ceil(E/a)−2T+N−J. Check the integer interval and keep the correction J authenticated. The other two use d instead of a and the public offsets of the [window](I0525-score-window.md). Add the separate range on U−S and the coordinate range on X+floor(d/2)−dH−cu. Take one combination of the resulting terminal projections after the product tests.

The part involving the two large arrays is a sum over stages, times and channels of

    H (a H + b X) + A X + B H.

Here a,b are row weights and A,B can also depend on the channel. They include the ticket projection, endpoint weights, offsets where relevant, correction projections and any [late filter](I0507-channel-join.md). Add the other digit reads and known terms separately. Use degree at most three in each time coordinate, then two in each channel coordinate. Fold the individual coefficient tables separately from H and X, including at off-grid points. In particular replacing the folded product of a and H by a folded source aH without a linkage check is insufficient.

[Short time blocks](I0518-lane-gram.md) can use one Gram on H and one mixed H,X. Only the symmetric sums of the off-diagonal entries are needed. The signed mixed partial sums are smaller than 2⁸⁵ when |X|≤2⁵⁹, |H|≤32786, including a block with 1024 channels. Keep the ordinary low-time projections and the late join. No sparsity or small integer argument applies to arbitrary verifier challenges.

## Eliminate every prefix value

Let p and c be the common final directions on time and channel. For each stage, take hₛ as its claimed H evaluation. The final coefficients below are the extensions of the separate weights at that point. Check the H-only and other terms, leaving the linear prefix target with

    λₛ = Aₛ + bₛ hₛ
    βₗ = Σ over s>l of λₛ.

The target is

    (Σₛ λₛ) E₀(p,c) + Σₗ βₗ Σₖ Uₗ(p,k) Wₗ(c,k),

where Nₗ(t,j)=Σₖ Uₗ(t,k) Wₗ(j,k). Absorb scale factors into these matrices and pad shorter inner axes with zeros. For attention use the [unrounded weighted values](I0436-virtual-mass.md) and O. For the [virtual FFN](I0443-virtual-swiglu.md) use the pointwise activation times raw Up and the Down matrix. The time projection applies to each product on the Boolean input before extension. It need not factor into the product of projected operands.

Fix all claimed h values before using fresh randomness for their authentication. At an honest h the equality is deterministic, including for a zero coefficient. At a false h the early opening checks must reject, even if the forgery also changes λ. Under [F0010](../Akita/Fold.lean) a fresh full coefficient vector on two differing fixed lists costs at most one field inverse in collision probability. Include all other source, sumcheck, statement and opening checks separately. An update proof must use the same model and inputs as the earlier path and authenticate every matrix contraction. The arithmetic induction uses the [per-step lifts](I0523-folded-prefix.md) on the Boolean trace, without lifting the random projection itself.

[F3557–F3563](../Akita/PrefixTerminal.lean) and the [axiom checks](../../bench/akita-opening-chain/results/prefix-terminal/axioms.log) cover the reflection, Gram, bounds and exact transpose. The speed question includes storing and recomputing X on the author side, proving the two projection arms, their shared point, the early digits, sparse exceptions and verifier cost.
