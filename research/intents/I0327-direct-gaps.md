---
id: I0327
from: [I0001, I0144, I0172, I0266, I0285, I0286, I0321, I0326, O0111, E02540, E02541, E02542]
keywords: [attention, shifted gaps, zero plateau, no pair witness, integer soundness, ties, exact exception, row product]
---

# When can the entire per-score commitment disappear?

Consider a score sⱼ on a live pair j with row i and a nonnegative integer function e on score gaps. Assume e(0)>0 and e vanishes from T>0 onward. To use the proof below also require that a zero of e stays zero on adding a nonnegative integer. The [clipped workload](I0264-causal-maverick.md) and [Q10](I0144-quotient.md) have radically different gap ranges. The first two retained histograms suggest a route where a reduced domain might suffice on many instances. This observation chooses a representation. It grants the verifier no new promise.

## Honest choices

Before any random test, bind the field reference mᵢ for each row, the input data determining all scores, a public window length L>0 and nonnegative offsets dⱼ. Fix the latter by a canonical list of distinct exceptional positions and class indices, with default zero. A public list reveals information. If the setting requires privacy, bind an equivalent sparse map with its own consistency and range tests. Do not drop those costs.

    Dⱼ = max(row i) − sⱼ
    dⱼ = L floor(max(0,Dⱼ−T)/L)
    xⱼ = Dⱼ − dⱼ

The alphabet is [0,T+L). Exactly the gaps ≥ T+L need a correction. There are at most floor(max(0,G−T)/L) nonzero classes for maximum possible gap G. An overflow goes to [T,T+L). [F2309–F2310](../Akita/DirectGaps.lean) prove these facts and preservation of all labels and ties. With no exceptions the entire early gap representation takes one short integer per row. No claimed public bound on the observed maximum is needed. An honest instance can use a larger window or more entries in the sparse list.

## What to check

Use virtual keys kⱼ=mᵢ−sⱼ−dⱼ. None of x, the exponential and the identity of an attaining position has to be sent per pair.

- Require membership of each kⱼ in the alphabet embedded in the field. Let xⱼ denote the corresponding integer.
- Require the sum of e(xⱼ) over displaced positions to be zero. Bound the sum a priori by their count times the maximum label, strictly below the characteristic.
- For each row let zᵢ be the number of live keys equal to zero. Check that the product of the zᵢ is nonzero. Use only live rows, or pad the product with ones. Live rows must be nonempty and shorter than the characteristic for honest completeness.
- Read the projected labels under the weights from the parent proof.

[F2311–F2314](../Akita/DirectGaps.lean) prove the exact implication. A displaced key cannot be zero, so each row has an original attaining score a with mᵢ=a in the field. For any other score b on this row, require |a−b|+dⱼ+xⱼ below the characteristic, using public spread, offset and table limits. Then a−b=xⱼ+dⱼ over the integers. This proves the maximum, preserves all ties and gives the original nonlinear labels. The verifier needs no independent integer decomposition of mᵢ.

## What remains

One product reduction on row counts can end in a weighted zero-indicator read. Combine this with the output, the mask and the unit direction in the [affine lookup](I0286-affine-lookup.md). Price its challenge-dependent field vector, table checks, padded occurrences, product messages and final linear reads. Check the sparse map at the terminal using the same public positions as the keys. A reduction in the size of the Akita input does not remove the quadratic occurrence computation. In particular a large dense alphabet can cost more than a [short code per pair](I0326-gated-labels.md).
