---
id: I0364
from: [I0001, I0284, I0307, I0363, F1950, F2168, F2511, F2512, F2513, F2514, E02662, E02663, E02665, E02666]
keywords: [causal attention, polynomial fold, Cauchy-Davenport, product of subspaces, dimension lower bound, transcript, sparse coefficients]
---

# Can the ordered block round use a smaller polynomial?

Fix a finite field F, two distinct incoming weights a,b and k≥2. Allow arbitrary linear maps P,Q from k-vectors to F[t] and S from F² to F[t]. On each suffix pair take a single product

    P(x) Q(y) S(u,v).

The suffix bit selects (u,v)=(1,0) or (0,1). Add the results and use any fixed F-linear functional on the formal message to recover the previous target. Require correctness for every pair of vectors, for both suffix cases. Equivalently the value for arbitrary u,v is

    (u+v) Σ_{i≠j} (a if i>j else b) xᵢ yⱼ + (au+bv) Σᵢ xᵢ yᵢ.

The [two bands](I0363-causal-bands.md) have P and Q on opposite powers, S(u,v)=ut+v. Check degree and dimension separately. A polynomial might have a large degree with few independent coefficients.

## Necessary dimensions

Taking (1,−1) gives the full diagonal pairing times a−b. This forces both P and Q to be injective. A suffix vector in the kernel of S must satisfy au+bv=0 on a diagonal unit and u+v=0 on a nonzero off-diagonal unit. Thus the three spaces have dimensions k,k,2.

Write AB for the span of products of nonzero subspaces A,B of F[t]. The linear Cauchy–Davenport inequality gives

    dim AB ≥ dim A + dim B − 1.

See [Bachoc, Serra and Zémor §7](https://www.math.u-bordeaux.fr/~cbachocb/articles/Vosper.pdf#page=25) for valuation methods in transcendental extensions. Here is a direct proof in the polynomial case. Choose a nonzero p in A of largest degree and a nonzero q in B of smallest degree d. The linear map

    (x,y) ↦ (x q + p y, coeff_d(y))

is injective. In its kernel a nonzero y would have degree greater than d. Then py has degree strictly greater than any possible xq. Thus y and then x must vanish.

Apply the inequality twice. Any space carrying the possible messages has dimension at least 2k. Its largest degree is at least 2k−1. The reversed powers attain both limits. A change of linear basis or omission of zero coefficients cannot produce a smaller general space.

## When the dimension becomes a packet bound

With 2k independently chosen channels over the field and one accessible suffix pair of each kind, every element of this span can occur. Use one channel per left coordinate and suffix kind. Set the left vector to that unit, the right vector arbitrarily and the remaining suffixes to zero. Linearity in the right vector groups all products for the same left unit and suffix. The old scalar is a nonzero functional, so each fixed target has at least |F|^(2k−1) possible messages. Any fixed-length packet identifying the entire polynomial given just that target then needs 2k−1 field symbols, even if its encoding is nonlinear.

This last count assumes unrestricted field inputs, enough independent channels and exact identification. It need not apply after a channel reduction, to actual quantized data, to a quotient with wraparound, to interaction with preexisting authenticated information or to a scheme exposing a cross-block total outside this polynomial. Equal incoming weights or a uniform terminal suffix also change the premise. No operation count follows from the message dimension.

[F2516–F2519](../Akita/BandRank.lean) prove the growth inequality, the three injections, the dimension and the degree bound. See the [axiom inspection](../../bench/akita-opening-chain/results/band-rank/axioms.log).
