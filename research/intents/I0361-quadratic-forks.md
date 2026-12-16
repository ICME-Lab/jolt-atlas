---
id: I0361
from: [I0001, I0009, I0010, I0011, I0013, I0021, I0029, I0044, I0046, I0048, I0049, I0051, I0076, I0107, I0108, I0162, I0266, I0284, I0296, I0298, I0312, I0360, F0005, F0006, F0008, F0026, F0034, F0035, F0036, F0038, F0040, F0041, F0051, F2071, F2074, F2491, E02652, E02653, E02654]
keywords: [Akita Fold, quadratic relation, LaBRADOR, diagonal extraction, three branches, unit differences, coordinate-wise special soundness, short kernel]
---

# Can the Akita response certify a quadratic relation on every block?

[Akita Fold equation 9](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/akita-fold.md) uses one challenge per block. [LaBRADOR §5](https://eprint.iacr.org/2022/1341.pdf#page=13) already authenticates cross dot products for amortization. Study which additional branch properties would be needed to check a projected application relation on the same recomposed response. Keep the simultaneous draw for now. This proposal changes the relation passed into subsequent proofs.

## A coordinate line

Let R be a commutative ring, X,Y modules, H a common linear map X→Y and B an R-valued bilinear form on X. B may put the two factors on different panels. Fix images eᵢ, desired diagonal values qᵢ and a function f on the whole challenge grid. Use an alphabet C embedded by a into R, with every difference of distinct images a unit. Require along every line in coordinate i that

    f(t) = a(tᵢ)² qᵢ + a(tᵢ) l + b,

with l and b depending only on the other coordinates and fixed prefix. For an honest source x with qᵢ=B(xᵢ,xᵢ), the full expansion of B(Σ cᵢxᵢ,Σ cᵢxᵢ) has this form. The coefficients for i<j are B(xᵢ,xⱼ)+B(xⱼ,xᵢ). The other coefficients need no separate extraction for a diagonal-only claim.

Assume a set of exact branches with arbitrary responses z(t) satisfying both

    H z(t) = Σᵢ a(tᵢ)eᵢ,     B(z(t),z(t)) = f(t).

Take three points with coordinate values a₀,a₁,a₂ and all other coordinates fixed. Dividing each response difference from the first point by its challenge difference gives two weak sources. Their H-images coincide. If the sources differ then clearing denominators gives a nonzero kernel vector as in [I0048](I0048-forks.md). With a subadditive difference size, challenge difference operator bound D and response bound M, the kernel vector has size at most 4DM.

Otherwise write both responses as z₀+(aⱼ−a₀)x. Taking the two secant slopes and subtracting yields

    (a₁−a₂) B(x,x) = (a₁−a₂) qᵢ.

Unit cancellation works even over a ring with zero divisors. No symmetry, inverse of two or honest global formula for z(t) was used. The bound on (a₁−a₀)x is 2M. There is no comparable bound on x by this argument. In particular, a low-bit application still needs its integer guarantees.

## How many branches?

A fraction strictly greater than 2/|C| of the full uniform grid supplies such a line for every coordinate. Map each accepted point and arbitrary replacement symbol to the point obtained by updating that coordinate. A fiber of size at least three exists by counting. Lines need not share a center. Taking up to three exact transcripts per coordinate suffices for this existence argument. At two symbols a₀,a₁ on a line the polynomial q(T−a₀)(T−a₁) vanishes for every q, so even a zero response with zero image need not determine the quadratic coefficient.

[Akita Definition 10.30](https://opencryptology.org/2026/1983/text) uses pairs along each coordinate, with descendant checks in each child. The density result does not supply the new extraction algorithm, its success probability, the outer binding of f, exact recursive subproofs, a concrete SIS estimate, response retry accounting or Fiat–Shamir security. [LaBRADOR §5.6](https://eprint.iacr.org/2022/1341.pdf#page=20) changes the order to save cross terms. A later message depending on the varied coordinate cannot be used as an unchanged offset in this proof.

## Application test

For a head dot product on S lanes, place Q in forward powers of U and K in inverse powers with U^S=−1. A constant coefficient recovers one scalar dot product. A common time or head contraction can act on positions outside that orbit. A scalar check of that one coefficient would not imply the full ring equation above. The price of obtaining all needed coefficients, authenticating the cross data and accommodating the actual masks is decisive.

See [F2499–F2503](../Akita/QuadraticForks.lean) and the [axiom report](../../bench/akita-opening-chain/results/quadratic-forks/axioms.log).
