---
id: I0712
from: [I0001, I0521, I0525, I0601, I0705, I0706, I0708, F3039, F3498, F3508, F3533, F4019, F5129, F5133, F5147, F5153, F5191, O0373, E05033, E05076, E05079]
keywords: [forced changes, dense predecessor, adjacent scales, signed ties, sharp threshold, integer chord, sparse corrections]
---

# At which divisors can every coordinate be forced to change?

In the [integer ceiling rule](I0705-ceiling-direction.md), h is the nearest vector at d=a+1 and G(h,d)≤0. A predecessor z may be any integer vector with G(z,a)>0. The [earlier exception](../Akita/DiscreteRadius.lean) shows that h need not work. The [dense controls](../observations/O0373-ternary-scores.md) suggest that 1024 entries can be necessary in the full interval but only 1023 on the older high band. Maximize the number of changes after allowing the prover to choose the cheapest valid predecessor. Distinguish this question from just counting changes of the two nearest vectors.

Try to find a sharp upper threshold in a for the full 1024 changes with R=8192, including parity and the signed tie rule. Check attainment with all the range and guard assumptions that survive into the joint packet.

## Exact price of retaining coordinates

Write vᵢ(t)=t(2Xᵢ−at), k=round(X/a), λᵢ=vᵢ(kᵢ)−vᵢ(hᵢ). The [retention criterion](../Akita/KeepPrice.lean) is

```text
a positive predecessor can keep every i in S  iff  Σᵢ∈S λᵢ < G(k,a).
```

In particular, even a single retained entry is impossible exactly when every λᵢ≥G(k,a). The best witness keeps all ties and takes k only at an allowed position with positive gain. For a>2R every change then goes from h>0 to h+1 or from h≤0 to h−1. Neither magnitude exceeds R. See [the axis bound and trimming](../Akita/OutwardPair.lean). A positive jump from zero can only tie under this rounding rule.

## Sharp thresholds

Suppose every position must change. Write S=Σhᵢ², L=Σ|hᵢ| and A=R². For a large enough to make every jump at most one, each strictly beneficial change has 1≤λᵢ≤2|hᵢ|+(a mod 2). The two scores at a satisfy

```text
G(h,a) = a(S+L−A)+Σ |hᵢ|λᵢ ≤ 0
G(k,a) = a(S+L−A)+Σ (|hᵢ|+1)λᵢ > 0.
```

The [coordinate decomposition](../Akita/JumpPrice.lean) and [integer bound](../Akita/ForcedBudget.lean) give S+L≤A−2 by parity for R=8192. The integer chord through 255 and 256 implies L≤261631 in 1024 dimensions. Hence aA < (a+2)(A−2)+(a mod 2)(261631+1024).

| Prior a | Minimum changes in the constructed row |
|---|---:|
| 17072574 | 1024 |
| 67108860, greatest even a permitting all changes to be forced | 1024 |
| 67240189, greatest a permitting all changes to be forced | 1024 |
| 800000000 | 1023 |

[The witnesses](../Akita/DenseExamples.lean) have a unique positive predecessor. A [general palette lemma](../Akita/Palette.lean) handles simultaneous additive statistics from the same short frequency table. The [three-word interval](../Akita/RetainRow.lean) accepts the best retained witness because its score is between the unchanged and nearest scores. The [full projection](../Akita/RetainPacket.lean) preserves the criterion for arbitrary retained sets simultaneously over every row of an admissible group. [The four distances](../Akita/ExactPacket.lean) are attained with all field checks in a singleton group. In the old high band at most 1023 changes suffice and that guarantee is sharp.

The result rules out relying on a small worst-case number of edits in these witnesses. It says nothing about their average density in a model. The exact shape of a beneficial increment suggests sharing its address with the range decomposition, including the sign constraint at each endpoint of the current direction.
