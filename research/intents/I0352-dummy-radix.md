---
id: I0352
from: [I0001, I0069, I0139, I0167, I0216, I0256, I0266, I0341, I0350, I0351, F0110, F0604, F2441, F2442, F2445, F2449, E02620, E02621, E02624, E02625]
keywords: [arbitrary radix, Lagrange basis, signed digit, dummy power, multiplicity, sparse histogram, trailing degree, Akita]
---

# Can the same product force more than one bit per Akita digit?

Use the independent random coordinates z and Y=z−u of the [binary check](I0351-dummy-digits.md). Write d+1 for the radix, with d>0. Choose any d+1 distinct field labels v₀,…,v_d for the honest values of a committed code c. For a signed w-bit source with d=2ʷ−1, one choice is vⱼ=d−j−2^(w−1) in the field, assuming the characteristic exceeds d. An arbitrary submitted field value still has to be safe.

Let ℓⱼ be the Lagrange basis polynomial for vⱼ. At a public key a use

    G(c,a) = Σⱼ ℓⱼ(c) (z−a)^(d−j) Y^j.

At code vⱼ this supplies d−j real factors and j dummy factors. The total degree in z,Y is at most d. For each position of weight w, compare G(c,a)^w as part of the product with

    Y^(D−N) ∏ᵢ (z−kᵢ),

where D is total capacity, the sum of d w. Each active position has positive w.

## Why an arbitrary field code is safe

Work first over F[z] and then in one more variable Y. The product on the occurrence side is a nonzero monomial in Y. Every divisor with nonzero constant coefficient must have degree zero. Indeed the lowest and highest degrees add separately under multiplication in this integral domain. The target has width zero.

If c is off the grid, every ℓⱼ(c) is nonzero, including ℓ₀(c) and ℓ_d(c). Hence G has both a nonzero constant coefficient and a nonzero term of degree d in Y. It cannot divide the target. [F2452–F2456](../Akita/DummyRadix.lean) prove these implications for a generic grid and positive radix exponent. This works even with repeated real keys, without assuming c is an integer or that the table rows are different.

## What to charge

One signed source now represents a block of binary counts at the cost of degree d in that source. Addition of independent occurrence weights would change the identity. Include both product proofs and the cost of the last high-degree reduction on table digits. The binary case still has the cheapest per-digit polynomial. The [earlier pairing rule](I0069-half-tree.md) for small digits may reduce the degree of some parts if its extra square is accounted for. The chosen example of a signed grid is a completeness convention only.
