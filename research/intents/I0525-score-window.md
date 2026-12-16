---
id: I0525
from: [I0001, I0151, I0216, I0249, I0360, I0505, I0514, I0516, I0521, I0522, I0523, I0524, F3197, F3410, F3500, F3502, F3503, F3504, F3506, F3512, F3515, F3523, F3529, O0234, E03686, E03692, E03693, E03694, E03695]
keywords: [discrete normalization, interval encoding, mixed moment, implicit energy, dyadic slack, ternary choice, virtual range, adjacent score]
---

# Can one selected short test certify both sides of the crossing?

Two public moments and one divisor per row in the [discrete radius](I0521-discrete-radius.md) are expensive even on the short model. Reconsider the [old interval label](I0151-root-interval.md). Keep one small range on the energy and spend a public choice to avoid testing both score distances. A folded query can use the underlying products directly.

## Two linear forms

Take S=⟨H,H⟩ and T=⟨H,X⟩, initially only in the field. At the adjacent divisors a<d let H=RN(X/d) and permit a public correction j at a. Let J=2⟨j,X−aH⟩−a‖j‖². Set j=0 and J=0 when the unchanged H suffices. Put c(t)=ceil(E/t) with the integer stabilizer E. Then

    e = d(S+R²)−c(d)−2T
    g = 2T−a(S+R²)+c(a)−1+J
    F = e+g+1 = (d−a)(S+R²)+c(a)−c(d)+J.

Both e and g must be nonnegative. The minus one excludes equality at the lower divisor, including when a divides E. Prove the correction projection when present, including its signed lift. After the residual intervals give X=dH+ρ with |2ρ|≤d and energy S≤L², the absolute correction is at most

    (d+2(d−a)L)‖j‖₁ + a‖j‖₁².

A sufficient test is to check that bound and |J| below 2⁶² before lifting their field equation. Validate the public integer j, its support and its powers. Choose an improvement J≥0 for honest rows.

## Energy first

Let U be the top of a W-wide window and V=U−W+1. Require 0≤V≤U≤min(2⁵⁶,L²). Use the [preliminary bound](I0516-centered-lanes.md) |Hᵢ|<2²⁷. Constrain the virtual U−S in [0,W). Now [F3410](../Akita/EnergyGuard.lean) lifts S to this interval. Require these public tests

    d²U ≤ 2¹¹⁴
    d(R²−V)−c(d) ≤ 2⁶³
    d(R²−U)−c(d) ≥ −2⁶³.

For R=32·2^h take the provisional W=2^(h+12) and U=max(W−1,min(L²,R²−ceil(E/d²)+W/2)). This is a window proposal, with the displayed tests and a fallback for any uncovered row. The first test suffices for the [prefix induction](I0523-folded-prefix.md) with the registered update caps and the [ladder residuals](I0522-radius-ladder.md). Use that argument to establish the true X and H before lifting a score.

Write M=⟨H,X−dH⟩. Cauchy and the rounding bound imply |M|≤2⁶¹. Since e=d(R²−S)−c(d)−2M this gives |e|≤3·2⁶². Neither T nor dS has to fit one field word as an integer.

## One of three intervals

Compute A and B as F at V and U respectively. Require 0<N≤A≤2N and B≤min(A+N,2⁶⁰), for example taking N as the largest power of two at most A. These comparisons use the authenticated J. Choose one quantity before the lookup comparison and prove it lies in [0,N).

| Encoding | Quantity | Covered e |
|---|---|---|
| Left | e | [0,N) |
| Middle | e−(A−N) | [A−N,A) |
| Right | g | [F−N,F) |

Their union is exactly [0,F). Drop the middle when B≤2N. A dishonest choice cannot make an invalid e valid. All three quantities have absolute value at most 3·2⁶²+2⁶⁰, so congruence to a digit below N lifts at P=2⁶⁴−59. The upper width bound B≤A+N is only needed for coverage. Soundness uses A≤F≤2⁶⁰.

Represent both ranges by a virtual low word and [early digits](I0524-weak-tags.md). Their joint terminal is a linear combination of S,T and public or separately authenticated terms. The coefficients of S and T can vary with the row. Proving that combination can use a single quadratic channel reduction. The public choice leaks an interval. The question here is communication and time under the stated disclosure model. This construction provides no privacy guarantee.

[F3530–F3537](../Akita/ScoreWindow.lean) and the [axiom audit](../../bench/akita-opening-chain/results/score-window/axioms.log) establish the deductions given the stated checks. Always account for a fallback, boundary divisors without a predecessor, the logical ranges, proof of the selector, sparse corrections, filters, counts, row coefficients, sumcheck and openings. Compare with transmitting moment words in a common authenticated packet.

On [the ten frozen histories](../observations/O0236-score-window.md) there are only 13 forced middle choices in 1929336 rows despite a nominal three-way test on almost all of them. Retain a binary vector and encode the exceptions sparsely. Test that conclusion when every subsequent projection consumes the changed direction.

[Reflect the right ticket](I0529-prefix-terminal.md) beforehand to use a single mixed coefficient for all three choices. The smaller score range and the energy range then use the same two Gram contractions as direct moment checks.

[The propagated check](../observations/O0243-prefix-history.md) needed no fallback on any of 15 new arms. At p=16,h=10 only 13 of 1308492 rows used the lower-divisor correction. Preserve the escape path for other inputs. The next question is whether the savings survive the overhead of authenticating those corrections.
