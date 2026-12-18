---
id: I0729
from: [I0149, I0247, I0285, I0613, I0728, O0327, O0375, O0381, F4169, F4355, E05234, E05235]
keywords: [verifier scaling, causal diagonal, reflected triangle, query and key, rotary phase, time basis, contraction]
---

# How many time profiles does the verifier need?

The [read timings](../observations/O0381-single-root.md) show a trace product more expensive than the three native verifications together. This is compatible with a short sumcheck. Its last value can itself be the evaluation of a large, implicitly described table.

Consider a block of heads at the same point in the reflected triangle. Let B denote the common coefficient matrix and D the diagonal with its own time vector. The two families are independently weighted. For each head the value projection is a multiple of the difference between a weighted column sum and a product with the row sum. D cancels identically. Its contribution survives in the key and mass equations. Compute the common orbital sums once, retain the head weights separately and bring the missing time factors back only at the final point. The [mass factorization](../Akita/FactoredRows.lean) and [mixed slabs](../Akita/MixedSlabs.lean) give both axes before applying this change.

The four rotated time profiles have a different source. Each is a product of one of two time vectors with one of two registered tables, identical over heads and layers. Transpose once per profile. Measure the reduced cost on unchanged, independently verified proof bytes. After eliminating head by time products, test how much time dependence remains, including the direction ladder, lookup columns, random tags and public phases. A new short proof should retain all coefficient checks, including those with an empty or inactive slab.
