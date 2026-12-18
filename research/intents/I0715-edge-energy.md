---
id: I0715
from: [I0001, I0504, I0706, I0708, I0709, I0711, I0712, I0713, I0714, F0734, F0738, F3408, F5162, F5187, F5191, F5317, F5324, F5330, F5333, F5337, E05106, E05116, E05117, E05118, E05119, E05120]
keywords: [endpoint duplication, energy recovery, adjacent scores, guard elimination, hidden direction, binary interpolation]
---

# Can a change of address remove the entire energy check?

The two slacks constrain the difference of the scores. By [F5162](../Akita/CeilingWitness.lean), with residual r=X−dh and J=k−h,

```text
G(k,d−1)−G(h,d) = R²+‖k‖²+Σ J(2r−dJ).
```

On a valid maximizer nonzero changes already have small correction terms. For soundness this must hold even on unused raw addresses and before either score has lifted. Duplicate only the true ends of the interval. If the error is small, recover the predecessor energy from the difference of two field equations, then the current energy and both integer tests. Seek the weakest initial shortness assumption that makes this work. Compare with [the pooled guard](I0706-pooled-guard.md).

Consider the [short projection](I0714-loose-directions.md) as a way to certify this loose condition at low cost. Also check how to combine the two gain products when the energy is absent. Separate direct arithmetic, fixed-data rejection probability, extra transcript messages and synchronization.

## Result

Yes, on the scale band 536805376≤d≤1073610751, in particular throughout [I0695](I0695-shift-cell.md). Let U and L be unsigned 14- and 16-bit residual words. Let B be the top bit of U, and J be −1 at U=0, +1 at U=16383 and zero otherwise. Use

```text
r = 65536(U−1−J)+(d−1073610752)B+L−⌊d/2⌋
h = (X−r)/d in the base field
k = h+J
```

[The complete address](../Akita/EdgeAddress.lean) satisfies the nearest interval even for an adversarial encoding. Each half has 8191 ordinary chunks plus one duplicate at a true endpoint. Every retained-set optimum has such addresses. The duplicate allows the predecessor to move by one at a cost of at most 131072 in the displayed identity. The exact honest bound can be much smaller. The raw bound applies before lifting either score, which is the decisive part.

[The lift](../Akita/EdgeEnergy.lean) assumes a representative within 2²⁷−2 for each h and the two field comparisons with [three slack words](../Akita/SlantWord.lean). For 1024 coordinates the predecessor energy is at most 1024(2²⁷−1)². The score difference therefore lifts to e+g+1. The two slack bounds give ‖k‖²≤603971585, hence ‖h‖²≤2‖k‖²+2048 and the unconditional upper comparison. The other comparison follows by subtraction. No pooled guard is needed, and there is no row-count limit in this lift.

[The field output](../Akita/EdgeCell.lean) uses an external |X|≤2⁶² bound. [The packet equivalence](../Akita/EdgePacket.lean) recovers precisely the field image of the rounded row, with the exact [retention condition](../Akita/RetainRow.lean). With no required retentions apply [F5336](../Akita/DirectionChecks.lean). A third local range on h+8191+B gives a deterministic fallback. Its 44-bit address size matches [I0713](I0713-local-addresses.md) on the overlap. With a short projection only the two residual ranges remain locally. The short replies and evaluation of projections have a separate cost.

The two compared gains use h(2X−dh) and k(2X−(d−1)k). A weighted product round can use one interpolated pair with an extra scalar. Explore how to include the shortness check in that same round.
