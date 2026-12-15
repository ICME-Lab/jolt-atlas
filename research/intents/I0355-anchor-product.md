---
id: I0355
from: [I0001, I0107, I0216, I0256, I0266, I0292, I0350, I0351, I0352, I0353, I0354, F0310, F1468, F2041, F2452, F2453, F2457, F2461, F2462, F2466, F2467, E02619, E02620, E02630, E02632]
keywords: [sparse multiplicities, padding, corrected product, independent dummy, subset membership, two points, high addresses, Akita]
---

# Can the padding correction stay untrusted?

Use the [padded list](I0354-anchor-padding.md). For N occurrences on M keys let B be the number of low count possibilities, L=floor(N/B) the list length and b=ceil(log₂(min(L+1,M))) the number of correction bits. Use a low [radix product](I0353-radix-product.md) of capacity M(B−1), for example g positions of radix R at each key when B=R^g. Let

    U = N+B(2^b−1)
    V = BL+M(B−1)
    D = max(U,V).

The correction polynomial A is the product of b binary factors for the public anchor, with weights B·2^j, times Y^(D−U). Test two fresh independent pairs z,Y on the same prebound layout.

    P(K) A = P(list)^B ∏ᵢ G(cᵢ,aᵢ)^wᵢ Y^(D−V).

Here P(S)=∏ₓ∈S (z−x). Honest digits supply the same real roots on both sides. The two sides have equal capacity D so the number of Y factors agrees as well. In particular b=0 is permitted.

## One forbidden root suffices

Suppose one fixed occurrence k is missing from the allowed keys. Assume also that the list contains only allowed keys. Substitute z=k, leaving Y indeterminate. The left side vanishes regardless of A. Each factor G on the right is nonzero as a polynomial because evaluating it at Y=k−aᵢ gives (k−aᵢ)^d. This follows from the sum of its interpolation weights being one for every cᵢ. Different factors can use different witness points. Their product is nonzero in the integral domain. The other list and dummy factors are nonzero too.

[F2468–F2472](../Akita/AnchorProduct.lean) give at most D²/q² conditional loss for a missing key using the true products. A may be any fixed polynomial within the degree budget. The result certifies membership only. If an application also needs the exact multiplicities, extra factors on the two sides can mask each other. In particular one identical invalid anchor digit on each side cancels as a polynomial factor.

## Checking the list

For the interval of M=WH integers, bind two early digits l,h per list address and use l+Wh as its key. Test l<W and h<H by scalar products on small dictionaries. Identical dimensions permit one common interval test on 2L entries. For different dimensions use separate tests or prove that a shared dictionary enforces the two roles. A table at every address is unnecessary. The address proof must constrain the actual linear combination in the main product. For a nonrectangular interval account for a partial row, extend the public cap only when the integer implication survives, or choose other dimensions.

Fixed discrepancies on prebound data can share the same two draw pairs if every true equation is independently required. If the address list is bad, choose one offending fixed address test. Otherwise use the main missing key. Charge the largest corresponding comparison degree in this argument. An adaptive choice of which equation to check, or a later mix of unchecked roots, needs a separate analysis. The commitment and product reductions, the treatment of public coefficients and transcript conversion remain outside this result.
