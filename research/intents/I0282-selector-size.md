---
id: I0282
from: [I0001, I0022, I0024, I0025, I0026, I0052, I0073, I0162, I0204, I0266, I0269, I0279, I0281, F0136, F1861, F1891, F1913, F1916, E00135, E01680, E02187, E02309, E02310, E02314, E02315, E02316, E02317]
keywords: [interpolation, simplex lattice, constant weight code, one-hot, address, polynomial degree, additive rank, sumcheck, Akita]
---

# How many small coordinates pay for a later arbitrary function of an address?

A short value can index an arbitrary table, a vocabulary or a selected expert. The [top-K check](I0281-top-set.md) projects the unknown addresses against later coefficients. Investigate the joint cost of supporting all public functions after encoding. A family of equality weights at every possible Boolean challenge already includes all indicator functions, so its linear span is the whole space. A fixed small list of functions may have much smaller rank. Count m independent input scalars, the degree d of the decoder and the degree of validity tests separately.

## All polynomials

A representation by degree-at-most-d polynomials over m field inputs has at most binom(m+d,d) independent reads. Homogenize using one constant coordinate. Evaluation on one chosen encoding per label gives a linear map on the monomial coefficients. Any independent relation among those monomials lowers its rank. This restriction allows arbitrary encoders.

Attain the bound with integer nodes u₀,…,uₘ of total mass d. Store only the first m. Form the last by subtraction and check all m+1 with the degree d+1 polynomial ∏_{j=0}^d (X−j). Require (m+1)d<p. At a valid node v use the [simplex basis](https://people.math.sc.edu/Burkardt/presentations/fem_basis_2013_fsu.pdf#page=13)

    Lᵤ(v) = ∏ᵢ binom(vᵢ,uᵢ).

Each factor uses the falling factorial divided by uᵢ!. The product has degree d. If u≠v one position has uᵢ>vᵢ and hence a zero factor. Fix a map from nodes onto the prescribed labels, mapping surplus nodes to legitimate labels. This permits multiple encodings, so compare decoded labels when testing distinctness. If unique encoding is required, reject surplus nodes by a projected indicator. An alternative uses [constant Hamming weight](https://www.usenix.org/system/files/sec22-mahdavi.pdf#page=7) d in m+1 binary coordinates. The product of d selected bits gives binom(m+1,d) possible reads, with quadratic bit tests on all coordinates.

## Additive reads on separate blocks

For one packed physical polynomial consider a degree-d function of the cell value at each site plus an arbitrary constant. The sum has only 1+md coefficients. A nontrivial row equation on these same powers leaves at most md independent outputs. Reach md by allowing one nonempty cell. Use d nonzero symbols per cell and zero for empty. Check each with the degree d+1 vanishing polynomial. On this alphabet define univariate Lagrange indicators ℓₐ of degree d and require

    Σᵢ (1−ℓ₀(xᵢ)) = 1.

The characteristic must exceed the number of cells. The projected value of an arbitrary f is Σᵢ Σ_{a≠0} f(i,a) ℓₐ(xᵢ). Extend individual powers of the same physical cell with multilinear coefficients, so the terminal needs only one cell evaluation. At d=2 use x in {−1,0,1}, count x² and read positive and negative via (x²±x)/2 in odd characteristic. The cubic validity test costs degree four with a multilinear weight.

| 128 labels | Stored scalars | Minimum fixed signed bits before padding | Decoder degree | Local validity degree |
|---|---:|---:|---:|---:|
| Index in binary | 7 | 7 | 7 | 2 |
| Simplex, implicit last | 15 | 30 | 2 | 3 |
| Weight two, implicit last | 16 | 16 | 2 | 2 |
| One nonzero ternary | 64 | 128 | 2 | 3 |
| One set bit | 128 | 128 | 1 | 2 |

Offset 0,1,2 by −1 and negate binary inputs for the signed convention. At m=14 the full quadratic dimension is 120. Both the simplex at m=15 and the weight-two code at m=16 have 136 nodes. In a shared 16-bit trace plane the number of slots can matter more than these bit counts. Exposing the index itself changes the problem.

## Retaining one terminal through an extra reduction

A single final Akita point does not force additivity. For a quadratic and individual cubic checks at the time endpoint, append any virtual affine cells and extend to a binary length. Write the scalar as

    C + Σᵢ xᵢ ((A x)ᵢ + bᵢ + uᵢ xᵢ + vᵢ xᵢ²).

For the index sumcheck extend x, Ax+b, u, v separately. At r bind just a claim a for x(r). Substitute it in the terminal. The remaining unknown is linear in the inputs via the transpose of A. Add a fresh multiple of a−x(r) and continue on the physical feature axis. If a was false only one mixer can cancel a fixed residual. If a was correct the mixer cannot cancel a false terminal. This also works for a=0. For pure quadratics absorb the diagonal into A to keep degree two. The 16 binary sources require four rounds and one scalar, nine field elements after eliminating the last affine bit algebraically. The cubic of an implicit simplex cell instead fits the degree-four expression with the cell present. This schedule has separate time, verification and transcript costs. It does not follow from the rank bound.

## Several labels

The [sparse-set test](I0281-top-set.md) permits one label in each of K independent addresses. It also permits K active cells in a larger family with at most one label per cell, using an authenticated active count and a designated active position for the cut. If the label of each nonempty cell is drawn from a fixed list, every K-set must have a matching. This is a [combinatorial batch code](https://arxiv.org/abs/1102.4951) with an additional bound d on the load per cell. For K≥2 at most one label per cell may have that cell as its sole option. Counting options yields m(d+1)≥2n for n labels.

A family of selectable partitions can use [perfect hashing](https://digital.library.adelaide.edu.au/items/a6c38d04-4ecf-4801-83cc-36a185401f86). For n=2ᵃ take binary cosets of a subspace U avoiding all nonzero differences D of the selected labels. If U has dimension t, any vector outside U+(D∪{0}) extends it by one dimension and preserves avoidance. Such a vector exists if 2ᵗ(1+K(K−1)/2)<n. For n=128 and K=8 this suffices for dimension three, giving 16 cells of eight labels. Disclosing a partition or committing its choice costs extra. The use of binary cosets concerns addresses only. Price the cut, actual routed payloads, validity degree, inactive positions and any private selection of coefficients before considering an implementation.

[F1917–F1928](../Akita/SelectorSize.lean) and the [axiom reports](../../bench/akita-opening-chain/results/selector-size/axioms.log) cover rank on the stated coefficient spaces, validity of integer nodes, the three indicator rules and the capacity numbers. They make no claim about the later sumcheck composition, a matching implementation, Fiat–Shamir or execution time.
