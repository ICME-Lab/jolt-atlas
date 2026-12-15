---
id: I0341
from: [I0001, I0069, I0088, I0095, I0102, I0266, I0286, I0327, I0335, I0337, I0338, I0339, I0340, F0109, F0110, F0234, F1967, F2376, O0128, E02594, E02595]
keywords: [Akita, quadratic key, reflected alphabet, signed digits, pair interpolation, weighted histogram, asymmetric lookup, guard, membership]
---

# Can Akita's paired digit roots halve an arbitrary weighted table?

[Akita §6.1](https://opencryptology.org/2026/1983/text) pairs opposite signed digits under w(w+1) for a range predicate. [The earlier four-bit construction](I0069-half-tree.md) already uses two functions of that image for an arbitrary read. Move the same algebra to the large application lookup. Combine it with the [projected histogram](I0286-affine-lookup.md). There is no change to the PCS.

## Field membership and values

Use B=C+1 consecutive integers, C below the characteristic. A nonzero starting point can be subtracted first. For an initially untrusted field expression x put

    P(x)=x(C−x),   D={P(j) | 0≤j≤floor(C/2)}.

The factorization P(x)−P(j)=(x−j)(C−x−j) works in the whole field. Membership is equivalent to x being an exact integer representative in the interval. [F2382–F2384](../Akita/PairedKeys.lean) give this equivalence and the exact cardinality ceil(B/2). A field value outside the interval cannot hide on a second branch.

For every public label f and representative j, set

    v(P(j))=(f(C−j)−f(j))/(C−2j)
    u(P(j))=f(j)−j v(P(j)).

Use v=0 at a fixed point. Then f(x)=u(P(x))+x v(P(x)). In particular this distinguishes the zero endpoint and C even if C has zero exponential weight. No prior trust in the row maximum or the sign of a score difference is needed. The same representation works for an arbitrary asymmetric quantization table. [F2385–F2386](../Akita/PairedKeys.lean) recover each original weighted total as a diagonal sum on the paired alphabet.

## A single projected table for both moments

For every original direction wⱼ use both wⱼ and x wⱼ. Include a unit among the original directions. For each f use both u and v. Bind every cross total before the independent direction challenges. Check the prescribed sums of the diagonal entries. The dimension of the small matrix is 2K by 2J for K functions and J original directions. The late histogram has only ceil(B/2) field elements. This holds for multiple slots by extending their weights by zero and using the common guard.

[F2387](../Akita/PairedKeys.lean) gives fixed-prefix false acceptance at most

    1/q + (N + ceil(B/2) − 1)²/q²

for a bad field key or an incorrect original weighted output. Require N below the characteristic, both exact reciprocal tests on independent poles drawn after the projected histogram, and binding of the original sources and totals. Use the original integer lifts and shift tests after recovering the labels.

The independent reconstruction bound in [I0339](I0339-band-price.md) still holds. The original x is also read in the numerator here. The paired key alone does not reconstruct it. The main cost is checking a square and a product of private values for every occurrence. It is unsound to multiply their extensions after a random read. The appeal of this method depends on reducing those products efficiently and on the signed geometry of a smaller late group.
