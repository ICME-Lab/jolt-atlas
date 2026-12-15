---
id: I0338
from: [I0017, I0254, I0284, I0285, I0328, I0337, F1942, F1943, F1957, F2368, E02585]
keywords: [independent verification, shared histogram, physical key, physical value, GQA, transpose, direct gap, row scale, Akita]
---

# Which data does a global direct-gap endpoint read?

Give each logical query head h a slot label and map it to a physical key and value head g(h) in the same slot. Write i for a query row and j for a causal position. Use zero coefficients at every inactive position. Reduce the occurrence side of the [shared histogram](I0337-shared-histogram.md) to two reads a and b of the key and weight respectively. Start with V=1 for the low radix, so the key is m−Q·K−δ. Write Vⱼ below for the physical value after its common channel projection.

## Collect the actual coefficients

Let λ mix the unit, β the displaced flag, γ the row-product endpoint u and ρ the slot's output functional. The unit, row and displaced directions may be global when checking the whole union for membership, nonzero row counts and zero displaced mass respectively. Only the output functional needs a separate coefficient for each slot. For this variant there are 2(S+3) claimed scalar totals for S slots and two output columns, or 864 bytes at S=24. Fix every cross total before the directions are mixed. All counts and sums used to infer individual zero conditions must satisfy their own integer lifts. In particular the mass bound covers all changed cells together.

Let base=λ+γu, with A,U,P from the projected output and division tests, private scale S and row output o. The mixed weight is

    base + β flag + ρ [ S (2 A (Vⱼ−o)+A+U) + P ].

[F2371–F2374](../Akita/UnionTerminal.lean) separate the sum a·key+b·weight into

1. a physical key contraction with the transposed −a-weighted query,
2. a physical value contraction with b weighted by 2ρAS,
3. the remaining row terms, including the two reads of displacement and flag.

Transpose the second physical endpoint back onto the row factor at a product query. The first uses [I0284](I0284-physical-keys.md). Neither step replaces a sum of products on Boolean points by a product of extensions at one random point.

## Conditions for a common proof

All recipients must be able to reconstruct or check a and b, the slot map, the projection coefficients and the position rule. Bind Q, K, V, row representatives, S and o on the joint trace. Authenticate additional row factors and the displacement list wherever they are private. Require the same value projection within each contributing physical head. More general projections can need a channel axis or several terms. The formula gives no permission to treat one slot's private inputs as public to other recipients.

The two scalar contractions, row products, read compression, reduction of the shared tree, assignment of a recipient's slot and transcript soundness still need to be priced or proved separately. A dense source of coefficients a or b could erase the advantage of omitting the cell tape.
