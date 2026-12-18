---
id: I0755
from: [I0098, I0181, I0202, I0736, I0747, I0752, I0753, I0754, F0118, F1333, F5555, F5598, F5600, O0396, E05343, E05344, E05345, E05346]
keywords: [grouped product, causal rectangle, shared challenge, work predicate, head batch, tile number, address consistency, histogram]
---

# How many label products should share one histogram?

Group full squares of width w crossed at the first differing bit of the time coordinates. The lower half of the interval supplies keys and the upper half queries. Stop splitting at a chosen bottom width W and handle the remaining inclusive triangles densely. Every level has T/2 rows per head and T/2 columns in the disjoint union of these squares. Complete squares contain T(T−W)/2 sites per head in total.

## Two address reads

Pack G full squares of one width into a batch, subject here to Gw ≤ 65536 and Gw² ≤ 2²⁸. Encode a position by two signed words after centering. Look up the query row at a=gw+i and the key at b=gw+k. Both dictionaries have a public tile column. Require the two tile columns to agree at a fresh multilinear list point. If the records are fixed before the draws, any inconsistency gives a nonzero multilinear polynomial. The coordinate functions at those addresses can include projections of the row coefficients, the value and the two factors of the dense test point. Put any weight of the common tile on just one side. Require real membership of every address in both tables. The tile test alone cannot establish membership.

For security retain actual, fixed base-field values on the dense side even for malformed label runs. Specify how the true unprojected operands are obtained before applying the local error bound. The full attention statement must connect the head, query and key maps consistently to the model. The address proof, equality test and aggregated sumchecks have further charges.

## Independent grouping of histograms

Full batches may share a gap histogram across scales and head blocks. Choose its grouping before any product challenges. Verify each group separately and use a single slope and pole for all groups. The two bags must be fixed before this joint draw. If one is false, choose it independently of the draw. Its own degree bounds the joint exceptional set. Merely multiplying all groups into one global equality changes the argument.

Counts need binding, Booleanity, a correct total and table linkage. With total degree up to 2³¹−1 a 23-bit independent predicate on the same ideal query suffices for a local 120-bit term at the Akita field size. At 2³¹ the rounding boundary changes. Compare exact group sizes, nonce exhaustion, the number of committed count bits, the degree cost of testing all other reductions and any extra communication. These choices need not agree with the capacity of a temporary GPU buffer.
