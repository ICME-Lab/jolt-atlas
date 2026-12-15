---
id: I0350
from: [I0001, I0081, I0107, I0144, I0167, I0175, I0208, I0211, I0216, I0256, I0266, I0292, I0322, I0345, I0349, F0175, F0310, F0885, F0887, F1468, F2285, E02618, E02619, E02620, E02621]
keywords: [binary multiplicities, dummy root, affine compression, polynomial identity, Schwartz-Zippel, exact multiset, product tree, Akita]
---

# Can one extra coordinate in a product test replace the counter constraints?

A one-sided comparison [can use powers](I0345-gap-polynomial.md) with a weighted occurrence argument. Its most important competitor uses two ordinary scalar occurrences per channel with a wide range table. Revisit the cost of all scalar range tables, including gates and quantized residuals. [The earlier product strategy](I0256-binary-trace.md) uses separate bit and total checks. [LogUp-GKR](https://opencryptology.org/2023/1284) and [Sable](https://arxiv.org/pdf/2611.14083#page=9) allow field counts in a rational check. The present question concerns a product tree and exact multiplicities.

## The pairs that should match

Let N be the true occurrence count and D the public sum of the positive integer weights of all digit positions, with D≥N. Each position has an allowed table key a, weight w and an early Akita source c. Allow an arbitrary field value for c in the proof. Form the following abstract multisets of pairs.

- Put every occurrence k at (k,0) and D−N dummy copies at (0,1).
- Put w copies of (ca,1−c) at each digit position.

For independent u,z chosen after all inputs, project (x,y) to x+yu and multiply z−(x+yu). In particular a zero digit contributes z−u, and a one digit contributes z−a. Only the table side changes its leaf calculation. The occurrence product needs the public multiplier (z−u)^(D−N). Evaluate the equality directly, even at a zero factor.

## What prevents a forged value?

[F2440–F2444](../Akita/DummyProduct.lean) treat arbitrary multisets. Regard a bivariate product as a monic polynomial in z with coefficients in F[u]. Its multiset of roots in this integral domain recovers every pair with its integer multiplicity. A wrong pair multiset therefore gives a nonzero polynomial. Its total degree is at most D because both variables occur together in linear factors. A single trial has conditional error at most D/q, with q the field size. Two independent ordered pairs on the same fixed data give at most D²/q². Reusing u would not give this bound. Later messages may depend on the draws if they still enforce the actual scalar identities.

Matching pairs force 1−c to be zero or one and preserve every real occurrence. Positive digit weights make bitness automatic. Distinctness of the allowed keys is unnecessary for membership. A subsequent use of counts attached to individual aliased rows would need more information. The result uses integer root multiplicities, so neither a positive-count lift nor D below the characteristic is required for exact recovery. A useful probability bound still needs D small enough compared to q.

## Limits

For one fixed dummy u, an arbitrary c can map a table row a≠u to any k by c=(k−u)/(a−u). An adaptive choice after u breaks the argument. The idea of an independent scale has the same normalized form when z≠u. The direct comparison needs no inverse. The degree can greatly exceed N, especially when a wide exponent range is given to every key. Capacity, the number of short sources, the reduction of both products and the cost of binding the public or private table need separate accounting. The argument alone gives neither a time estimate nor a complete transcript theorem.
