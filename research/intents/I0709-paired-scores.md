---
id: I0709
from: [I0001, I0359, I0360, I0520, I0525, I0658, I0660, I0693, I0705, I0706, I0708, F0114, F0171, F2483, F2484, F2485, F2486, F2487, F2489, F5138, F5166, F5191, O0358, E02647, E02651, E05034, E05042, E05044, E05045]
keywords: [quadratic projection, complementary equality weights, paired products, adjacent scores, pooled energy, difference of squares, fixed residuals]
---

# Can two scores per row and one pooled energy share a single product per cell?

[The earlier sign test](I0359-sign-products.md) assigned the two endpoints of each pair complementary Boolean addresses. Products of their equality weights agree, while the two squares are isolated at different corners. Can the same mechanism test two quadratic scores per row and a shared guard, with no auxiliary cross sum?

Seek an arithmetic result for any fixed errors. Generalize the encoding before specializing it to [the joint normalization bracket](I0708-joint-slack.md). Keep all claims conditional on the inputs, targets and public coefficients being fixed before the test. Separate the cost of a single product of linear forms from computing its operands, reducing it and checking the terminal values.

## Transfer from sign checks

All five earlier Facts F2483–F2487 lie in the least-linked set in [the original scan](../observations/O0358-theorem-transfer.md). Even F2487, the final polynomial count, had no direct user inside its own file. Here the product identity, polynomial representation, nonvanishing, degree bound and count all become direct dependencies.

Assign a pair of complementary corners to each actual row. [F5193–F5196](../Akita/MirrorSlots.lean) allow up to 2ⁿ⁻¹ rows with n coordinates, with no need to fill the unused pairs. Let A,B be the two equality weights of that row at one common point ρ. Then AB=M=∏ⱼρⱼ(1−ρⱼ). [F5197–F5200](../Akita/MirrorTest.lean) test two arbitrary errors per row plus one common scalar through squared weights and M. Zeros of M cause no division.

For desired errors uᵢ,vᵢ,c, test

    Σᵢ [Aᵢ(Aᵢ+Bᵢ)uᵢ − (Aᵢ+Bᵢ)²vᵢ] + Mc.

The coefficients at Aᵢ², Bᵢ² and M are uᵢ−vᵢ, −vᵢ and c+Σᵢ(uᵢ−2vᵢ). This triangular transformation preserves simultaneous vanishing by [F5201–F5204](../Akita/MirrorMix.lean).

## Common reference

Let gain(y,h)=Σⱼ hⱼ(2yⱼ−hⱼ), the difference of the squared distances from y to zero and to h. Check gain(y,h) and gain(y,k) against fixed targets in each row, together with the sum of all h² against one fixed group target. At each coordinate set f=Ah, g=(A+B)k and z=(A+B)y. The key identity of [F5205](../Akita/MirrorScore.lean) is

    (f−g)(2z−f−g) = A(A+B)h(2y−h) − (A+B)²k(2y−k) + Mh².

Sum the single products and subtract the weighted targets. [F5206–F5210](../Akita/MirrorScore.lean) work for arbitrary fixed data, including wrong values off any promised input support. They use no auxiliary cross-sum claim. Both operands are linear in the three coordinate values with coefficients fixed by the row and ρ.

## Normalization

For adjacent trials d and a=d−1 use y=X/d, leave h unchanged and replace k by (a/d)k. If the two slacks are e and g, the targets are

    u = (dR²−e)/d
    v = a(aR²+g+1)/d²
    c = guard + Σᵢ(66847232−allowance(tᵢ)).

[F5211–F5217](../Akita/ScoreCast.lean) with [the explicit packet](../Akita/ScorePacket.lean) connect these to the original congruences in any field of characteristic 18446744073709551557. The scales are public and nonzero in that field. The guard is fixed before drawing ρ. [F5218–F5220](../Akita/ScoreProjection.lean) give completeness and a bound for a wrong output or scale of at most 28/|S| of a uniform nonempty evaluation grid S¹⁴ for groups through 8191 rows. All coordinate ranges, virtual lows, plans and input assumptions remain in effect.

This compares products of linear forms. Forming the operands costs row-dependent scalar operations. Reducing their product and authenticating the resulting linear forms still cost work. The fixed-error fraction does not cover adaptive claims, the proof transcript or other checks. No GPU performance or whole-system security estimate follows.

A next question is whether degree 28 can be reduced by changing only the weights while keeping the one-product constraint.
