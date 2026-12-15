---
id: I0271
from: [I0001, I0092, I0093, I0094, I0115, I0123, I0124, I0127, I0168, I0254, I0266, I0270, O0031, O0113, F0218, F0219, F1788, E02208]
keywords: [Qwen3-0.6B, SwiGLU, affine tail, translated activation, Q4, shared table, low residue, rounded product, Akita]
---

# Do translated intervals survive the Q4 product rounding on Qwen3?

In the [Q10 control](../../bench/akita-opening-chain/research/qwen-fold/gate.py), the gate g is signed 14-bit and u is signed 20-bit. The table computes a=f(g) with f(g)=max(g,0)−D(|g|), where [the defect](I0092-seven.md) vanishes at magnitudes at least 82. The multiplier input is floor((a u+8)/16). This differs from a gate with two plateaus and no product rounding. Look for a route between the 19 octal cells and two large independent range and activation tests. Keep the two high rounding cells in each 21-cell panel in their own account.

## Two types using 131072 rows

Write u=16b+c with b signed 16-bit and 0≤c<16. Use 65536 rows for b. For −2048≤x<2048 use the other 65536 rows for

    (type(x), x, c, f(x), z)     z=(f(x)c+8) mod 16 − 8.

Divide x into the central region [−2032,2032) and the intervals [−2048,−2032) and [2032,2048). Use distinct tags for these three classes and for b. For positions in the two outer classes supply a nonnegative integer t≤384. Shift by −16t on the left and 16t on the right. The left output is zero and the right output increases by 16t. Interior positions use zero shifts. A strict ordered list fixed before compression may expose the addresses, sides and t but requires no extra commitment. Count even zero-shift outer classes. An omitted class must pass the interior hit and reconstruct the same rounded g.

These intervals cover [−8192,8192). For all valid choices f(g)−f(x) is divisible by 16, so a u has the same residue as f(x)c. On the Boolean cube use

    16w = a(16b+c) − z.

Here z has a centered alphabet and the product bound must be enforced before a modular inference. The right side is quadratic in the stored values. Keep the actual activation a in the signed source and subtract its known shift in the table test. Use linear corrections for both that shift and the recovered g. The [unshifted Akita layout](I0115-paired-limbs.md) can still be preferable. Five signed words are 80 bits, compared with 57 payload bits in 19 signed octal cells. The two narrow columns c and z use only four bits each. Measure coefficient count, padded payload, lookup work, challenge configuration and recurrence size independently.

A decoder restricted to one row of each of two disjoint fixed types with 2¹⁷ total rows has at most 2³² possible row pairs. Exact independent recovery of all 2³⁴ combinations of g and u is impossible from those rows alone. This counting argument permits auxiliary symbols, larger tables, reused types and other statements with fewer reachable combinations. Inspect the original octal witnesses on multiple input lengths before choosing a scheme. A shared alphabet may affect the projected comparison in ways that a bit count misses.

## Projection with two primary words

The [integer proofs](../Akita/QwenTranslations.lean) and [axiom reports](../../bench/akita-opening-chain/results/qwen-translations/axioms.log) cover encoding, coverage on both sides, shifted low product, the row-pair obstruction and projection. [The reconstructed streams](../observations/O0114-qwen-translations.md) test the exact residue on six input files. For a different proof retain only p=16x+c and b in the early signed source. Let K and Y be the signed gate and activation shifts and d=Y/16. With h=floor((f(x)c+8)/16),

    g=x+K,  u=16b+c,  w=f(x)b+h+Yb+dc.

For known projection weights l,m,n on g,u,w the total per unit equals

    lK + (16m+nY)b + (l/16)p + (m+nd−l/16)c + nb f(x) + n h.

Only c, f(x), h and the class need functional reads from p. All other terms are linear or public. The scalar b still needs an exact signed range check. The challenge is to open this calculation without committing all four functional outputs or relying on the observed support.
