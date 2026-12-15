---
id: I0343
from: [I0001, I0002, I0009, I0034, I0069, I0269, I0339, I0341, F2382, F2383, F2384, F2387, E02189, E02595, E02600]
keywords: [cubic polynomial, dictionary lower bound, exact membership, quadratic extension, Frobenius, discriminant, modular obstruction]
---

# Can a cubic improve on the two-to-one reflected key?

Require P(x)∈D exactly when the field element x is an integer in [0,C]. This is the membership obligation before relying on a row maximum or any dishonest integer representation. Unlike decomposition of an [arithmetic progression polynomial](https://link.springer.com/article/10.1007/s00605-020-01422-7), only the set of accepted points in the actual field matters here. No identity of monic range polynomials or divisibility of the window length is assumed.

## An obstruction particular to the extension

Let F have size p² and characteristic p. Assume C≥4 and 2C²+6<p. For a genuine cubic with arbitrary coefficients in F, [F2401–F2402](../Akita/CubicKeys.lean) force injectivity on [0,C]. A dictionary must have at least C+1 keys. By comparison the [quadratic](I0341-paired-keys.md) attains ceil((C+1)/2). The rise in degree actually prevents a collision under these conditions.

1. Normalize the cubic to X³+aX²+bX. If two different allowed inputs collide, division leaves a third root in F, possibly repeated. The full preimage requirement puts that root inside the interval as well. Vieta's formulas force a and b to be fixed by Frobenius. See F2395–F2396.
2. At an allowed integer i, divide P(X)−P(i) by X−i. Its quadratic discriminant is Δ(i)=(a+i)²−4(i²+ai+b). This is fixed by Frobenius. In this quadratic extension it is a square, by F2400 and the [finite-field square criterion](https://leanprover-community.github.io/mathlib4_docs/Mathlib/FieldTheory/Finite/Basic.html#FiniteField.isSquare_iff). Both roots are therefore in F. By closure they must both be in [0,C]. By F2397 the discriminant is the square of an ordinary difference dᵢ of magnitude at most C.
3. The second difference is −6. Thus dᵢ²+dᵢ₊₂²+6=2dᵢ₊₁² first in the field and then in the integers by F2399. The size condition here concerns only squares and their sums, even if the cubic evaluations themselves wrap.
4. The five inputs 0 through 4 are enough. Reducing the three integer equalities modulo 5 rules out all patterns of squares. F2398 checks this finite contradiction.

For p=2⁶⁴−59 the comparison covers upper endpoints through 3037000499. This includes the entire clipped domain, the observed Q10 window and the local Q10 bound after splitting off two or more low bits. The unmodified local bound of 8560336706 exceeds the displayed lift. The result does not constrain a test on an already authenticated subset of the field, a rational function, a tuple of keys, a different extension degree, or a protocol that rejects extra roots separately. These are distinct ways around the premise.
