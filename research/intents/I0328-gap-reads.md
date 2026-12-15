---
id: I0328
from: [I0001, I0144, I0151, I0152, I0169, I0266, I0272, I0285, I0286, I0294, I0326, I0327, F1967, F2314, E02542, E02545]
keywords: [attention, virtual keys, affine lookup, two poles, row product, late commitment, ties]
---

# Can one late table check all the direct-gap reads?

Use a set of N live positions and the [direct window](I0327-direct-gaps.md) of B=T+L distinct integers embedded in F. On valid keys let X(k) be the integer represented by k and define the two public functions e(X(k)) and [k=0]. Extend them arbitrarily off the table. For a missing key the integer used by the ideal read may also be arbitrary. The membership clause itself fails.

## Fixed prefix

Bind the score sources, row references, window, live layout, exception map and all other inputs. Use the [parent reduction](I0285-attention-rows.md) to obtain the weights wⱼ and claimed weighted exponential output. Require the claimed product of row zero multiplicities to be nonzero. Reduce that product on the [binary tree](I0152-tree-endpoints.md) to a read with coefficients uᵢ. Account for factors padded by one as a known term. The remaining endpoint is Σᵢ uᵢ zᵢ.

Take the four directions wⱼ, 1, [dⱼ≠0] and uᵣₒw₍ⱼ₎. Before the next projection bind their eight cross totals against the two functions. Three are prescribed, namely the output, zero on the exception mask under the exponential and the endpoint on the row weights under the zero indicator. The other five scalars cannot be freely repaired later. If there are no exceptions, remove that direction and its two totals.

## Late commitment and error

Take three fresh uniform scalars a,b,c, then bind one Akita table of B field elements

    Cₓ = Σ_{j with kⱼ=x} (wⱼ + a + b[dⱼ≠0] + c uᵣₒw₍ⱼ₎).

Test both projected totals against C. Check the [same weighted occurrences](I0286-affine-lookup.md) at two independent fresh poles with the same fixed C. Retain all collision and zero-denominator checks. [F2316–F2319](../Akita/GapReads.lean) give the fixed-prefix error at most 1/q + (N+B−1)²/q² for an incorrect required read or missing key, with N below the characteristic and q the field cardinality. This assumes exact testing of the projected equalities and pole checks. Budget their implementations separately. It also assumes the exact preceding reductions up to their terminals. A product reduction can itself accept an incorrect product with additional error.

[F2315](../Akita/GapReads.lean) separates a terminal with arbitrary key and weight coefficients into the existing score and value reads, two row reads, the constant and the public offset and mask maps. A sparse public exception list suffices for the last two maps at a multilinear endpoint. Where applicable use the [Cauchy contraction](I0294-cauchy-terminal.md) for the public reciprocal table. The zero-indicator evaluation is a single Boolean equality coefficient. This does not require sending one committed field element per position.

## Cost boundary

On the clipped workload a position alphabet near one million could still cost about 16 MB as a single dense unpadded late field vector. In Q10 even the positive span alone is 63·2²⁰ keys. The number of labels, the number of distinct integer keys, the live pairs and the actual coded Akita capacity are four different quantities. A direct window benefits from small realized spread, while a short address may benefit more from broad repeated plateaus. Neither removes the O(N) fraction leaves. Check a third option when the physical score differences have a known common divisor or their support can be certified by a smaller alphabet.
