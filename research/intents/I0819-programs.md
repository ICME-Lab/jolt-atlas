---
id: I0819
from: [I0001, I0778, I0786, I0797, I0807, I0808, I0810, I0817, F6268, F6269, F6507, F6513, F6514, F6517, F6521, F6526, F6568, F6572, F6840, F6844, E05810, E05811]
keywords: [chronological replay, sumcheck, ordered product tree, fraction tree, analytical test, prefix policy]
---

# Can the public sequence itself supply the annotated questions?

The local proofs of [I0807](I0807-protocol.md) require the book to contain particular implications, each at the challenge used in its reduction. The mathematical order was given in [I0808](I0808-cuts.md). The goal here is to derive the required membership from this order for all ordinary and deferred sums and the nine large recursive walks.

## Response order

Use a list of typed moves. Each move has a finite response type, a subsequent message type and a fee at most 232. A pure post uses a singleton response with a zero fee. In the oracle interpretation such deterministic posts are part of the input to the next actual draw or final verification. They need no extra query. A public gate may reject, and the data and control of the remaining computation ignore all the analytical tests. Fix the public start and a function from starts to programs once for the protocol.

The only additional input of each test is a fixed candidate $w$. At each draw use the loss set of F6507, so the price holds even on malformed histories. Later applying a local implication still requires its own proof of the price. [F6871–F6875](../Akita/Q4Program.lean) define the replay laws. [F6876–F6878](../Akita/Q4Chronology.lean) compile a program to the policy of F6568. For every accepted public transcript and every candidate the compiled book supplies exactly the memberships needed by the structural induction. The set of losses need never be computed by the verifier or the retry algorithm by [I0817](I0817-retry.md). No assumption on the distribution of an accepted transcript is made.

## Reusable packets

* An ordinary sum can have an extra scalar $k(w)$ known only in the proof. Its starting claim is $g+k(w)$, its next offset is $a k(w)$ at coordinate $a$, and its last claim is the public result plus the product of the coordinates times $k(w)$. [F6879–F6881](../Akita/Q4Ordinary.lean) give both cases for any number of rounds. Posting a triple with zero last component in a quadratic round is the same public message as posting the first two components with that convention.
* A weighted layer begins with the inherited pair and one posted curvature. It then takes two posted scalars per coordinate, carrying both homogeneous components. [F6882–F6884](../Akita/Q4LayerFlow.lean) place the questions even when the current point has zero coordinates.
* Fix the ordered interval function before the descent. In a product forest with $n$ initial coordinates and $k$ layers, the bill including the line is $k(2n+k+1)+1$. The count case has the additional five-coordinate split. [F6885–F6887](../Akita/Q4ProductFlow.lean) derive the endpoint in the actual address order.
* In a fraction forest of $k+1$ layers take the initial root projection before receiving the first two pairs. Each interior projection precedes the layer. In the last layer, receive the two cross terms before drawing the quadratic shift. Then use the shifted product and read the line at the last coordinate. The cost after the initial projection is $(k+1)(2n+k+3)+2$. [F6888–F6890](../Akita/Q4FractionFlow.lean) include arbitrary posted cross terms.

[F6891–F6893](../Akita/Q4Order.lean) compose the different widths without any distributional assumption. [F6894–F6898](../Akita/Q4ForestCost.lean) use both word intervals, both count intervals and the five slabs of F6278. The word program costs 1742 units. The count program costs 1064 with both root splits. The fractions cost 3716 with all five root projections. The sum is 6522 field units. The sum concerns the verification path. It is separate from the maximum charge of an author address.

This step provides subprograms for the two application segments. It establishes the questions at all depths and the leaves at all nine endpoints. Instantiating the other gates and connecting their actual values to those endpoints remain separate from these results.
