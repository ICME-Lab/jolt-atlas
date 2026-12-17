---
id: I0544
from: [I0001, I0162, I0321, I0368, I0473, I0516, I0521, I0522, I0523, I0524, I0525, I0527, I0529, I0531, I0532, I0543, F3039, F3199, F3236, F3237, F3500, F3512, F3513, F3515, F3522, F3527, F3528, F3544, F3545, F3547, F3548, F3549, F3657, O0235, O0240, O0248, E03820, E03821, E03822, E03823, E03824]
keywords: [Akita, direction digits, weak opening, variable width, residual interval, asymmetric radix, normalized input, subunit divisor]
---

# Can a normalization word also certify a coarse input?

The [calibrated cubic](I0490-integer-cubic.md) needs three copies of the direction exponent. Even at h=8 this leaves ten bits at E=24 for the four weight exponents and every refinement combined. Splitting a model alone does little here. Suppose the same direction can also be read at a cheaper scale, with both scales participating in a [coefficient test](I0532-level-product.md).

## Split an existing plane

Use the [ordinary ladder](I0522-radius-ladder.md) with divisor d=65536+(2ᵏ−1)c, k≥1. Let r=2ʲ with 1≤j≤8. Store coarse A and signed J with H=rA+J, in place of H. A row must satisfy the two memberships

    0≤u<2ᵏ,   −r≤2J<r
    0≤X+floor(d/2)−dH−cu<65536.

This enforces H=RN(X/d), A=RN(H/r). The upper digit u can have several encodings. Use it only for the range proof. When k+j≤16 the first pair fits one 65536-entry dictionary. Keep the other low implicit. For larger k split u again and price the extra positions. A single plane reduction on A+zJ supplies the new mixed input at a challenge z. The old direction for the score and subsequent full projections is still linear in the early sources.

Obtain a preliminary signed bound on A through the [centered filter](I0516-centered-lanes.md) or another valid certificate. For example |A|<2^(27−j) gives |H|<2²⁷ after proving the interval on J. Assuming an integer A only because H and J have small representatives is unsound. Without a bound one can set A=(H−J)/r in the field for any J. Charge the filter with its own challenge, energy budget and signed response widths.

## Give each shape its own type

Center u before matching. For a fixed j and width tag t use the base-field key

    u + 2³¹J + 2⁵²t.

Spacing the types by r in J would let a digit just outside the interval enter the wrong type. Let each match supply centered representatives v,w and a type t′. Require |t−t′|≤16 and valid dictionaries for every public type. With one common nonzero multiplier α and the [complete-word conditions](I0527-weak-pairs.md), suppose the two response caps are 1108343775 and 1081311, with multiplier mass ≤255. Then the three discrepancies after multiplication have absolute bounds

    B₀=1108343775+255·32768,   B₁=1081311+255·128,   B₂=255·16.

Their weighted sum of bounds is 18377078672345496543, below 2⁶⁴−59. Lift the zero combination, use the two successive radices and cancel the unit. This recovers the two matches and the type. A real combined Akita schedule still has to supply these simultaneous bounds on aligned words, including padding. The proof also applies directly with prior centered bounds |u|<2²⁷ and |J|<2²⁰. Another option uses two [fresh class draws](I0368-tuple-classes.md). Keep unprotected virtual lows apart or prove the saturation count of [I0524](I0524-weak-tags.md). Count the union of dictionaries and the cost of authenticating multiplicities.

## Extending the ladder down

At short prefix exponents a large minimum divisor clips even the direction at h=10. Prepend bands b/2ᵖ for 65536<b≤131072 at p=1,…,max(0,16+h−E), traversed from large p to small p. Use X′=2ᵖX and ε′=2²ᵖ ε where ε=4295·2^(2E−2). Each such band uses k=1, with 65536 as predecessor of 65537 in its own units. At a join both tests at the shared endpoint have the same sign. In finer units the step to the next point is two. The bottom predecessor has positive score even at zero input because 2^(E+p)≥65536·2ʰ there. Keep the two-trial rule and check the actual score window at the current scale. Account for the extra public band choice.

For the integer lift, suppose the scaled current coordinate has magnitude ≤2⁵⁹ from the checked energy, divisor and residual. Bound the prior unscaled prefix by 2^(E+30) from its own row. For E≤28 and h≤10 its magnitude scaled into this row is ≤2⁵⁸. Require the registered update times the largest possible shift to have magnitude ≤P−2⁶⁰−1. Lift the full scaled update using [I0523](I0523-folded-prefix.md), then divide. Require the same prior bound on the new prefix for the next response. The chronology of [I0529](I0529-prefix-terminal.md) absorbs these shifts as row coefficients. The cap, window and support checks remain part of any actual proof.

[F3658–F3667](../Akita/DirectionKey.lean) and the [axiom audit](../../bench/akita-opening-chain/results/direction-key/axioms.log) cover the radix separation, the two rounding intervals, the scaled lift, the score at the join and the bottom stabilizer condition.
