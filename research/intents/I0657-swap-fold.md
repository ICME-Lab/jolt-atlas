---
id: I0657
from: [I0165, I0347, I0460, I0522, I0524, I0529, I0586, I0634, I0635, I0636, I0647, I0654, I0656, F1749, F2277, F3562, F3563, F4016, F4311, F4421, F4444, F4487, O0284, O0343, O0357, E03689, E04144, E04673, E04674, E04675, E04676, E04677]
keywords: [dyadic denominator, residual stream, virtual upper, fixed alphabet, common prefix, Akita, denominator inverse, mixed moment, tagged lookup]
---

# Can each direction keep one ordinary digit and test its partner virtually?

Keep the entire integer function of [the 4B head registration](../observations/O0354-head.md). Let B=65536, W=2²⁰, m=2ᵏ, d=B+(m−1)c. The first passing ladder and its predecessor are unchanged. At each coordinate of a normalized direction H the biased residual R=X+floor(d/2)−dH must equal cU+L with U in [0,m) and L in [0,B). Use the public band and stride of the disclosure control. Fix all advice determining X before testing any range. The input may be only a field element at this stage.

## Swap which digit is early

| k | Early words | A | V | β | Queries besides signed H |
|---|---|---|---|---:|---|
| 0..16 | U | cU | L | 1 | k,16 |
| 17..20 | L | L | U | c | 16,k |
| 21..24 | u,e | ac(u+Be) | R−A | 1 | 20,20,20 |

Always form T=R−A=βV. At k=0 the only U is zero. At k=16 both ranges are ordinary. For k=17..20 use the inverse of the nonzero stride in the field before testing the virtual upper. For k>20 put a=2^(k−20) and use [the dense row bank](I0654-upper-bank.md). Any shorter bank requires a fallback. Lift after membership, preserving both individual digit bounds in the first two cases and only the combined bound on the bank. A small integer candidate for X must follow without assuming the update has already been lifted.

## Make the range width part of the key

Use the union of intervals [0,2ʲ) tagged by j=0..20. These 2²¹−1 cells include the ordinary words and the [vocabulary lows](I0634-wide-words.md). Reserve a legal duplicate or one fixed dummy at the last cell. Add (j−16)κ where κ is outside the prime subfield. Original expressions and claimed histogram keys must be over the base field and bound at the right rounds. At a Boolean position the target width is public. After folding, compute the multilinear extension of the marked value and use the actual tag schedule, including padding. Check that a change of width cannot be absorbed by an arbitrary malicious base-field expression. Keep table reduction and public repeated counts explicit.

## Keep the chronological point

For the [implicit stream](I0586-boundary.md) write the projected linear demand on V as λV, absorbing any second range on V in λ and an additive constant. With independent energy and cross weights a,b the Boolean identity is

    T(λ/β + bH) + H(aH+b(A−floor(d/2))) =
      λV + aH² + bH(X−dH).

Contract the factors as arrays, including the time-varying λ/β and bH. At the final point T enters linearly with unit coefficient on X. Fold dH and A as products on their original positions. Eliminate X through [the common suffix transpose](I0529-prefix-terminal.md). Check that earlier advice fixes each T. With a hidden stride, a separate inverse and its test would have to precede these folds. Price that variant separately. An implicit source does not save the materialization of its honest values on a device.

## Capacity

The [4B band counts](../observations/O0357-widths.md) suggest a saving near one test per coordinate compared with a uniform three-test residual. Count the duplicate k=16 separately. Compare 512 and 1024 count columns of 65536 entries. A narrower table can disclose repeated keys at a fixed power or use a fallback. Price the extra range work, physical storage, independent reader, proof bytes and actual CUDA shape transitions separately.
