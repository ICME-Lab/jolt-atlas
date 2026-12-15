---
id: I0344
from: [I0001, I0069, I0341, I0342, I0343, F2382, F2383, F2384, F2390, F2400, F2402, E02602, E02603]
keywords: [paired keys, quadratic composition, interval membership, extension field, reflected support, exact lower bound]
---

# Can the paired lookup be halved repeatedly?

Use a quadratic extension of characteristic p and require field-wide exact membership of x in [0,C] by testing Q₂(Q₁(x)) against a fixed dictionary. Both Q₁ and Q₂ may be any genuine quadratic with coefficients anywhere in the extension. Let C≥4, 2C<p and 2 floor(C²/4)<p.

[F2410](../Akita/SecondPair.lean) shows that at least floor(C/2)+1 entries are necessary. The [single pairing](I0341-paired-keys.md) already achieves this. There is no gain in applying the same idea twice. This is a result about a composition of quadratics. The [cubic argument](I0343-cubic-keys.md) and this one do not settle every degree-four map.

## Why the first pairing is forced

By F2403 every genuine quadratic is an affine output change of x(T−x). If 0 is accepted then T must be accepted as well. If C is accepted then T−C must be accepted. Both are therefore small ordinary integers. The size condition forces T=C by F2406. This remains true even when the rest of the test is an arbitrary predicate of that first quadratic. Absorb its affine output change into the outer quadratic.

## Why the second pairing fails

Write P(x)=x(C−x). If two distinct values in its integer image agree under Q₂, the center parameter U of Q₂ is their sum, an element of the prime field. The reflection y↦U−y of every allowed y=P(i) is then also in the prime field. F2407 uses the square criterion for this extension to show that there is always some field input x with P(x)=U−y. The composition accepts that x. Thus x must already be an integer in [0,C].

Consequently each integer P(i) has a partner P(j) in that image, and P(i)+P(j)=U. These sums lift to ordinary equalities because the maximum is floor(C²/4). The minimum and maximum must exchange places. The first positive value is C−1, whereas the second largest value differs from the maximum by only one or two. These facts contradict reflection symmetry by F2404–F2405. This proves the outer injection of F2408–F2409.

For p=2⁶⁴−59 these two size conditions hold through C=6074000999. The restriction to arbitrary field inputs is essential. A different test can also exploit information that the primary operands already have, such as separately checked bounded digits, an authenticated residue, or a public subset. The proof only rules out deducing the entire range from this one composed key.
