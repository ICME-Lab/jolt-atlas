---
id: I0373
from: [I0001, I0152, I0154, I0175, I0194, I0216, I0256, I0266, I0358, I0368, I0371, I0372, F0534, F0722, F0729, F0730, F0732, F0733, F0734, F0738, F0739, F1226, F2570, E02696, E02702, E02703]
keywords: [GKR, root differences, retained endpoints, product proof, known zero, comparison, signed weights, communication]
---

# Do the four product roots have to be transmitted?

The [support lookup](I0372-support-product.md) has two sides and two independent trials. For each trial both roots must agree. Let the two sides be the dictionary plus queries and the virtual expansion respectively. Use a binary product of common height d≥1 for each, padding all vacant leaves with ones. Keep two additional address bits for the trial and side. All paired leaves in a tree have the same trial and side.

## Begin from two zeros

At the top, interpolate the two left children in the trial bit t, and likewise for the right children. Form the product separately on each side. Let g(t) be the second product minus the first. The desired identity fixes g(0)=g(1)=0. Only the curvature needs to be sent. At the verifier's fresh draw u the updated claim is u(u−1) times that curvature. If either endpoint is false the discrepancy polynomial cannot vanish identically.

The next polynomial f(v) multiplies the two linear interpolations between the sides at the chosen trial point. It has endpoint difference f(1)−f(0)=g(u). Its two new symbols are f(0) and its curvature C. At draw v the updated value is

    f(0) + v g(u) + v(v−1) C.

The side weights have mass zero. This formula works without normalizing them. A wrong difference implies that one of the two endpoints is wrong for every possible new constant. Including adaptive messages at the second coordinate, the total conditional loss at the first two rounds is at most 4/Q. The two earlier independent full tuple draws in [I0368](I0368-tuple-classes.md) are separate from these composition coordinates.

## Remaining tree

Send both evaluated children and check their product. As in [I0194](I0194-endpoint-risk.md), prepend the fresh binary sibling coordinate. Bind it first in the next layer, interpolating between the two retained values with only a curvature. Leave the two high bits until after the low address coordinates. This order permits the [periodic implementation](I0371-aligned-runs.md) within each side and trial. Keep both high bits also at the last product when the [private-slope test](I0358-affine-copies.md) fails. The terminal is a single known linear combination of queried source reads after one more independent sibling projection.

For level i from 0 to d−1 there are 2+i sumcheck rounds. The first costs one field element and the others two each. Include two child values at every level. This gives d(d+4) elements and d(d+3) degree units for the quadratic rounds, using the retained pair at every intermediate boundary. A final scalar projection costs one additional unit. These figures exclude the initial membership test, class lengths, reduction to physical source points, disclosure, transcript binding and Akita.

At d=28 the comparison needs 896 elements of 16 bytes or 14,336 bytes. This covers a possible combined four-role tree. It does not include a client axis. A joint reduction is a change to the transcript and memory requirements, and does not establish a faster prover. In particular the [per-role controls](I0256-binary-trace.md) used two shifts with a shared tuple compression and a different last product.

See [F2571–F2575](../Akita/RootDifference.lean) and the [axiom inspection](../../bench/akita-opening-chain/results/root-difference/axioms.log).
