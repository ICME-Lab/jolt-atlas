---
id: I0688
from: [I0129, I0608, I0644, I0673, I0674, I0686, I0687, F1881, F4091, F4424, F4619, F4620, F4621, F4791, F4795, F4800, F4804, E04754, E04853, E04861, E04863, E04864, E04865]
keywords: [accumulator-aware quantization, AXE, exact register width, signed partial sum, normalization, triangular budget, arbitrary order, overflow]
---

# Do global signed bounds already protect every partial accumulation?

[AXE, Section 4.1](https://arxiv.org/pdf/2409.17092#page=6) bounds a dot product with independently bounded activations. For [a capped simplex](I0673-capped-mass.md), positive or negative parts can be more dangerous than the full sum. For [the signed shell](I0687-ratio-shell.md), recovering individual maxima may be unnecessary. Determine precisely when a signed accumulator can process every order. Work with words h and a signed weight column w, absorbing the step into w if the column acts on m⊙h. All signed source rows are permitted.

Let C(a)=Σmᵢ²aᵢ(aᵢ−1) on nonnegative integer vectors. Write K(B,v) for the maximum of Σaᵢvᵢ with QC(a)≤B. Test the candidate upper limit

    max(K(P−1,|w|), K(P,w₊)).

The second problem accounts for simultaneous half ties. The desired lower extreme uses the same formula on −w. Include an empty subset and keep the two ends of the signed interval distinct.

## Answer

[The necessity proof](../Akita/RatioSupport.lean) uses the signed extension of F4804. Any allocation in the first problem can be aligned with w under the strict budget. In the second problem remove positions with negative coefficients by setting their magnitudes to zero. Their triangular costs are nonnegative, so the remaining allocation still fits. Both aligned vectors have nonnegative products. When nonzero they can be enlarged without creating any negative products on omitted coordinates. Thus a nonnegative upper limit on the full sum implies both tests.

Conversely, a code at strict budget pays for every subset using its absolute products. At equality the signed rule forces h≥0, so [F4620](../Akita/CappedMass.lean) bounds every subset by its positive-part sum. [F4808–F4811](../Akita/RatioPartials.lean) give the exact result. All subset sums lie in [−B,H], for B,H≥0, iff

    K(P−1,|w|) ≤ min(B,H),
    K(P,w₊) ≤ H,    K(P,(−w)₊) ≤ B.

Equivalently, test only full sums against both endpoints over the entire normalized input domain. A single row can still have a large partial sum that cancels at the end. The theorem uses other possible rows as witnesses. It may be conservative on the restricted rows reachable by an actual model. With a prescribed starting bias shift both endpoints and check the empty sum. If a tile uses a different register, set weights outside it to zero for that test, while keeping the original normalization domain.

The resource problems are finite for positive steps and Q. Raising aᵢ from j to j+1 costs 2Q mᵢ² j. This gives a special case of [multiple-choice knapsack](https://doi.org/10.1287/opre.27.3.503). A [linear relaxation](https://www.mdpi.com/2227-7390/13/7/1097) can use a fractional final increment. Avoid assuming an unrestricted greedy procedure is exact for unequal rewards. These offline tests concern integer addition from zero. They do not establish runtime, input authentication or the safety of a different arithmetic layout.
