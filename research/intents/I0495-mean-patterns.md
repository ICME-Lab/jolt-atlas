---
id: I0495
from: [I0001, I0150, I0168, I0267, I0268, I0282, I0286, I0334, I0336, I0356, I0492, I0493, I0494, F0058, F0648, F1755, F1756, F1967, F2364, F2473, F3345, F3346, F3351, F3352, F3353, F3357, O0205, O0206, E03516, E03518, E03519, E03521, E03522, E03523]
keywords: [exact mean, partial assignment, shared mask, conflict graph, adaptive dictionary, field lift, common denominator, virtual range]
---

# How many 128-bit patterns must the verifier receive?

The [sparse mean](I0494-sparse-mean.md) needs few exception positions but carries information about every row. Where both possible answers pass, a prover can choose the same selector for otherwise different rows. The objective here is to authenticate the original mean, keeping all supplied tokens and both rounding directions. The choice of representation need not be unique.

## Two row ranges remove the scale and orientation from public data

Choose an integer target 0≤x<m. Bind r, u and an index k per row. Use one common table of 128-bit masks M. For each row define

    v = r m − 65536 − u,    tⱼ = u + (v−u) M[k,j],    yⱼ = r xⱼ − tⱼ.

Require u, v and all y in [0,65536). The row multiplier r may be any field element. When 0<m≤2¹⁸ and |x|≤2⁴⁶+2⁴⁴, the field equation

    (65536+u+v)x = m(y+t)

lifts to the integers. The left magnitude is at most 3·65536·(2⁴⁶+2⁴⁴) and the right at most 2³⁶. Their sum is below P. The nonnegative value y+t is strictly below 65536+u+v, which proves the required interval. This even permits any separately certified t between zero and u+v.

Two applications to N,d,o use the same H=2N+d−2do as [the original quotient](I0144-quotient.md).

- For the doubled form use m=2d, x=H. Bound |N| by d·2²³ and |o| by 2²⁸+2²³, or bound both V and o by 2²⁷. The honest construction below covers d<65536. Provide a second path for other rows.
- For the half form use m=d, x=N+h−do. Bind h and check h, e=d−2h and 1−e as three more ordinary row words. This forces e to be a bit and h=floor(d/2) by F2473 and F1756. Here even |N|≤d(2²⁸+2²³) and |o|≤2²⁸+2²³ suffice. All d in [127,130048] are covered. The signed bounds needed by other parts of the claim are separate.

## Fitting a bank before the proof

For 127≤m≤131071 take r=ceil(65536/m), a=rm−65536 and choose u,v as 0,a in either order. Above 130048 the scale is one and a<65536 still holds. Let Y=rx. Force the choice of a at Y≥65536 and of zero at Y<a. All other positions are free. Each row has a partial Boolean assignment. Rows may complement all their forced bits by exchanging u and v. For a fixed orientation, a common pattern exists precisely when no two prescriptions require opposite bits in a shared position. In contrast with the [two-cell score criterion](I0334-cell-conflicts.md), here it suffices to take the union of forced ones across the entire group. The argument also covers an empty group.

The bank may depend on the request. Bind it before the range challenges, together with all indices and the data fixing the expressions. Verify that the supplied entries are actually Boolean. Limit the measured format to 65536 distinct indices. If more are needed one can use the public version of I0494 or bind eight 16-bit mask words per row with a suitable decoder. A common masked choice can disclose input-dependent information. No privacy guarantee follows from putting the indices inside a commitment.

## One lookup per row at a separable terminal

For feature weights w and row weights p, use the public function f(k)=Σⱼwⱼ M[k,j]. The only term depending on the pattern is

    Σᵢ pᵢ (vᵢ−uᵢ) f(kᵢ).

Use [the affine lookup](I0286-affine-lookup.md) with this weight and an independent unit direction. Bind the ordinary and unit totals, draw the mixing scalar, bind the histogram, then draw both poles. F1967 gives conditional error at most 1/q+(R+K−1)²/q² for R rows and K patterns in a field of size q. Fix the bank, indices, weights and every claimed input before that step. The unit direction is essential even if the coefficient v−u vanishes. The remaining numerator projection, row products and index reads must still come from the original commitment. Additional independent feature directions or a nonseparable terminal may require more table columns.

[F3358–F3364](../Akita/MeanPatterns.lean) and the [axiom report](../../bench/akita-opening-chain/results/mean-patterns/axioms.log) cover the lift, two applications, compatibility and terminal identity. [O0207](../observations/O0207-mean-patterns.md) compares four ways of assigning patterns. It leaves the actual Akita evaluation and the price of the added weighted read open.
