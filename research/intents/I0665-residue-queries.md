---
id: I0665
from: [I0001, I0129, I0532, I0658, I0659, I0660, I0661, I0663, I0664, F0004, F4518, F4521, F4523, F4525, F4543, E03731, E04723, E04724]
keywords: [Ozaki II, CRT, residue channels, integer matrix product, monotone read, arithmetic progression, effective period, side information]
---

# Can a prover use fewer residue channels when it only needs a rounded answer?

A proposal by [Mazumder, Calotoiu and Hoefler](https://arxiv.org/abs/2609.37693) searches for low-precision matrix products computing integer residues. Its [§III-C](https://arxiv.org/pdf/2609.37693#page=4) discusses a near-full reconstruction bound even for floating rounding. Our inference procedure already fixes integer operands. It may need only a sign, a threshold or one of several [future rounded answers](I0661-reading-classes.md). Aim for an exact answer in this setting.

Fix all side information, including any independently available mass, norm or known part of a projection. The remaining scalar z lies in a specified support. A residue-only decoder sees z modulo each chosen channel. It cannot read the inputs or the unreduced accumulators. A channel may cost several GEMMs. First identify what the union of these channels must distinguish. Ask for the exact condition on a full interval and on an arithmetic progression. Check how the result changes with holes. An arbitrary memory representation as in F4522 need not behave like a residue.

All costs here concern honest arithmetic. Changing how a prover computes a witness preserves the statement if all arithmetic is exact. A check in the Akita field alone does not authenticate auxiliary residues. A claim of a shorter proof would also need the integer lifts and verification costs.

## Answer

[F4551–F4555](../Akita/ResidueQueries.lean) establish the following tests. With arbitrary prior and support, take each equal-prior pair on which some answer differs. At least one channel modulus must fail to divide the difference of the integers in that pair. Thus channel selection can use coverage of these pairs. The combined period P is the least common multiple, equal to the product for pairwise coprime channels.

Write z=b+gu for L≤u≤U. When the entire integer interval of u is attainable, the test for monotone answers is

    U−L < P/gcd(P,g)   or   the endpoint answers agree.

Indeed a short enough period makes the first period's endpoints indistinguishable. If the answer has convex fibers it is then constant throughout that first period, which contains representatives of all residue classes. For a family of shifted positive divisions with g nonnegative, the second branch means that no reachable decision boundary lies in (b+gL,b+gU]. This includes equality at the upper endpoint.

Holes matter. For support {0,2,5}, parity suffices for the test z≥4, although it does not distinguish 0 and 2. On [0,5] the same read requires period at least 6. Even with holes a claimed reduction needs a bound on the actual support, independent of the ambiguous observation. In particular, the support cannot be restricted to the desired answer after receiving that answer from the prover.

For a known stride, changing the product to one that returns u directly avoids losing common factors of P and g. That requires an implementation of the reparameterization. Where the offset is another unknown product it has to be charged.
