---
id: I0275
from: [I0001, I0144, I0264, I0266, I0268, I0270, I0272, I0274, F0049, F0058, F1720, F1831, F1832, E02234, E02235, E02237, E02238, E02239, E02240]
keywords: [zero plateau, Schwartz-Zippel, degree lower bound, selector, quantized attention, scalar lookup, signed three bits, signed thirteen bits]
---

# Can a local polynomial replace the weighted lookup of a one-word gap proof?

The [single source construction](I0274-gap-alphabet.md) uses two affine keys and a weighted functional read. Replacing the rational tree by ordinary membership with a low-degree pointwise rule for recovering the label would remove a large part of its cost. The plateau which enabled this alphabet also gives an obstruction.

## A lower bound for a fixed decoder

Let a common alphabet S have size N. Encode Z distinct plateau inputs by distinct pairs in S². Suppose a single rational expression p(a,b)/q(a,b) is defined at each encoded pair, equals zero on the plateau and has a nonzero value somewhere. The numerator is a nonzero polynomial with at least Z roots in S². Schwartz–Zippel gives Z≤N deg(p) using total degree. This holds for a chosen encoding of each input even if multiple encodings are possible. For a nonzero constant plateau apply it to p minus that constant times q. An invertible affine read of another pair of field values does not increase the degree under substitution.

For the full clipped envelope Z=1072398209. With N=35203 the degree must be at least 30464. Even with N=65536 it must be at least 16364. An aggregate relation, additional inputs, or a smaller reachable set may evade these hypotheses. This conclusion concerns one uniform pointwise function. It gives no lower bound on inference proof cost. See [F1836–F1838](../Akita/PlateauDegree.lean).

## A different allocation of sixteen input bits

Keep a 3-bit selector s∈[0,8) and a 13-bit word u∈[0,8192), with offsets 4 and 4096 in their respective signed sources. The projected multiplication depends on both. Define

    g(s) = ∏ⱼ₌₂⁷(s−j)
    c = (1+6s)g(s)/5040
    y = (1−c)u
    R = u−y+s−2+(295298+8191s)c.

Check s(s−1)g(s)=0 and require two scalar occurrences

    (0,16384(u−y),0)
    (1−c,D−R,y).

One common type contains (0,16384j,0) for 0≤j<65536. This is also a scaled copy of the residual alphabet of [the stride argument](I0268-interval-stride.md). The other contains (1,128j+min(6i,122),EX[j]) for 0≤j<2307, 0≤i<22. The final two windows overlap without leaving the same bin. The implicit fourth coordinate in a shared dictionary is zero. Require every other type to have a distinct tag and prove all projections under fresh challenges.

At s=0,1 the selector c is one. Use D−295296=16384j+8192s+u. The first occurrence forces a nonnegative u even if the witness is not honestly short. With s=2,…,7 the selector c is zero and u is the exact positive label. The gap is the selected fine start plus s−2. [The formal proofs](../Akita/PlateauDegree.lean) include the checks over the actual prime for arbitrary submitted words, both honest widths and the capacity bound. [Axiom inspection](../../bench/akita-opening-chain/results/plateau-degree/axioms.log) covers all nine results.

## Why retain both candidates?

The two keys of this scalar route need not determine the gap uniquely. On the plateau the first key and the second key can be identical for two different gaps whose s bits differ. On the fine branch six gaps may share both keys and a label. Project the actual products in s and u. Do not evaluate the product of interpolated inputs as the multilinear extension of their product.

The dictionary with 3142 additional stride rows and 4096 clipping rows occupies 123528 of 131072 positions. With those disjoint types, five offsets per fine row cannot cover all 295296 fine gaps. A four-offset alternative fits separately if other range types are removed. The projected vanishing check and c times u have individual degree at most eight before a multilinear equality factor. A weighted read uses at most degree nine. The honest payload of 16 bits still needs two independently readable sources. The old scalar construction already uses two physical sources and simpler reads. The one-word route eliminates a source but needs a late vector and fractions. Compare the entire protocol under the appropriate catalog before selecting one.
