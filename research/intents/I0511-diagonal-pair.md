---
id: I0511
from: [I0001, I0069, I0167, I0192, I0216, I0258, I0268, I0341, I0397, I0399, I0417, I0424, I0442, I0465, I0480, I0482, I0483, I0504, I0507, I0508, I0510, F1670, F2382, F3009, F3013, F3015, F3016, F3197, F3298, F3424, F3437, F3438, O0105, O0184, O0196, O0221, E02109, E03595, E03599, E03600, E03601, E03602, E03603, E03604, E03605, E03606]
keywords: [Gated DeltaNet, same-step feedback, triangular coupling, variable divisor, middle digit, complementary range, simultaneous lift, clock]
---

# Can the two reads of one value channel share a digit despite the feedback?

The [first gate split](I0510-split-gate.md) couples two independent adjacent value channels. The innovation U and post-write query Y in the same channel appear harder to couple because the second uses the first. In this recurrence the current write contributes 2^W times an integer inner product times U. For W≥8 this term vanishes modulo 256 in the integers.

## The simultaneous rule

Let B=65536, D=256B, 1≤k≤256. Let m and s be the signed innovation numerator and the query numerator before the current write. Write 256d for the exact diagonal coefficient. Set

    C=32768k+32640,   F=8388480+128k
    m+C        = Bk U + x + 256 y
    s+F+256d U = D  Y + y + 256 z
    0≤x,z<B,     0≤y<256k.

For any m,s,d the integer solution exists and is unique by [F3440–F3441](../Akita/DiagonalPair.lean). Take x=(m+C−256(s+F)) mod B. Divide (m+C−x)/256 by 256k to obtain U and y. Divide (s+F+256d U−y)/256 by B to obtain Y and z. The inner divisions have zero remainder. The innovation may use the current pre-write query residue. This is a deterministic joint arithmetic change and uses no future token.

For a clock with A=2²⁴, W=8 and L=256 take k to be the positive gate code j and M=65536 times the mantissa. Write H for a quantized key with ‖H‖≤j approximating j times the unit direction. Use HᵀP⁻ in m and QᵀP⁻ in s, so d=QᵀH. The current value term in m is M(j/256)gV. At j=0 use H=0, value term zero and k=1. Its unique U is zero because the first shift fits strictly between the two worst carry boundaries. Keep the query. Use the [clock and expiration inequalities](I0424-window-envelope.md) at the actual cutoff.

For j>0 put ρ=√(256/j). Then ρ H/256 has norm at most one, the interpreted drive is ρ(j/256)V and the interpreted innovation is ρ B j U/M. The effective gate on an exact direction is j/256. F3442–F3443 prove |m−Bk U|≤C, |s+256d U−D Y|≤F and ρ C,F≤M/2. Thus the interpreted error is at most a half and the [scaled trajectory bound](I0510-split-gate.md) applies given its other assumptions. The angular error in the quantized key remains a separate concern.

## Lift both field checks first

A residue in the field of size P=2⁶⁴−59 has no intrinsic low byte. Extract both signed representatives with |U|,|Y|≤2K for K=2³⁸−2²⁶ by a [common projection](I0504-block-filter.md) on the fixed sources or exact checks. Use the genuine trajectory bound at the first disagreement to identify m and s from the preceding verified writes. For example if |m|,|l|≤6400000·2²⁵ on the true execution, l=s+256d U, the first error bound and ρ C≤M/2 give |U|≤(6400000·2²⁵+C)/(B k). The true diagonal satisfies |256d|≤Bk by the key and query norms, so |s|<2⁵⁰. The actual bound required of each pre-write numerator is 2⁵⁰.

Use F3444 for the innovation with a=0 and then for the query with a=256d, still assuming only the preliminary bound on the claimed U. The two large terms together take at most 2²⁴·4K=2⁶⁴−2⁵². This leaves room for the pre-write numerator and both digits. Integer uniqueness now identifies the two true codes, allowing induction. A proof must authenticate the prefix reduction and diagonal, and supply the preliminary bound independently of this argument.

## A single fixed dictionary

Keep just the centered y as an early digit and derive x,z from the equations on the same wires. For variable j use the [Maverick complementary checks](I0258-router-ranges.md). Check x,z,y and 256k−1−y in [0,B). By F3445 this forces the correct middle interval. At a pole p the last two factors multiply to

    p² + p(256k−1) + y(256k−1−y).

The quadratic term in F3446 is common to both poles and can be evaluated initially in the base field. This still counts four factors per pair in the histogram and the root degree. A three-leaf representation using the combined factor needs a terminal quadratic reduction. An alternative is one middle label in its own tagged alphabet, paying for all used lengths. Both options keep three early inputs U,Y,y before any high parts. Recheck the signed encoding, weighted endpoints and extra checks. No time or quality result follows from this count.

See the [checked axioms](../../bench/akita-opening-chain/results/diagonal-pair/axioms.log). A different allocation of the same digit budget could preserve the original cutoff while avoiding a large change of key precision.
