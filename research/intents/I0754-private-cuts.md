---
id: I0754
from: [I0371, I0529, I0752, I0753, F0784, F2554, F5590, F5600, E05340, E05341, E05342, E05345]
keywords: [private prefix, untrusted digits, Boolean cube, fixed labels, multilinear extension, sparse attention, private lengths]
---

# Do the boundaries of label runs need range checks?

In [the label scatter](I0753-label-scatter.md), each coefficient vector must be fixed over the base field before a random test. The only integer quantities used by inference are the aggregate labels checked against the true table. Let the witness supply one base-field entry per digit of a run boundary. Extend the [binary cut evaluation](../Akita/RepeatBlocks.lean) to arbitrary entries.

Start with P=t and E=1−t at the top, where the extra digit t can place the cut after the whole domain. Visit the digits b from high to low. At a point with the corresponding coordinate r, update in parallel

    P′ = P + E b (1−r)
    E′ = E ((1−b)(1−r)+b r).

For honest digits these are the weights below the cut and at the cut. For arbitrary digits in the base field the two recurrences define two fixed vectors on the Boolean cube. The only requirement for a fold at a fresh extension point is to implement their true multilinear extensions. One implementation can use a sumcheck across runs for every step. A more compact argument must also pay for the private operands at the end.

For each public class with values cᵢ use the coefficient cᵢ times the difference of the next and previous prefix vectors, sharing each cut across both labels. Start at a zero cut and permit a final zero suffix. Boundaries may be unsorted or malformed. Every scatter and all downstream reads must use exactly those coefficients. This rule is confined to the arbitrary representation of labels. It cannot be used for the genuine key counts or the validity of a dictionary address.

With mass m, write the predecessor as m+d. To reduce the number of classes, split a large mass with nonzero remainder at K into (m−m mod K,d) and (m mod K,0), representing (x,y) as current x and predecessor x+y. Repeated addresses are free algebraically but require storage and retrieval. Under the 4096 total, at most floor(4096/(K+1)) extra addresses occur per row. Measure the cut and lookup costs under the actual batching before selecting a split.
