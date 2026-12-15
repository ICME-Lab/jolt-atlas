---
id: I0256
from: [I0001, I0167, I0216, I0251, I0254, O0032, O0097, E02085, E02089, F0885, F0887, F0890, F0892, F0893, F1654]
keywords: [Maverick, private counts, binary multiplicities, lookup table, GKR, bitness, first moment, Akita, product roots]
---

# Can the same trace opening remove the 25,165,824 public histogram bytes?

[The occurrence experiment](../observations/O0097-low-products.md) checks two products for each of 48 layers per request. A public histogram establishes the matching table product. The 24-slot [trace experiment](I0254-packed-trace.md) fixes its local trace before drawing either pole. Measure a simultaneous commitment to the counts. Preserve the projection statements and the two independent product comparisons. Price both communication and time, including a second production of low keys if required.

## Product identities

Extend the [binary multiplicity idea](I0167-multiplicities.md) and [FlashProve's join](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L138-L148) to roots G(j,v) for 32 digits and two poles. For committed bits b(i,j) and z(v) the two independent comparison points, take

    G(j,v) = ∏ᵢ [1 + b(i,j) (z(v) − i − 1)].

For each v compare ∏ⱼ G(j,v)^(2ʲ) with the occurrence product. The zero digit contributes one at every pole. A true digit contributes z(v) − i. Require the mass ∑ᵢⱼ 2ʲ b(i,j) to be the public number of active keys. The characteristic exceeds the full capacity 2¹⁷(2³²−1), so once the bits are Boolean this is an equality in the naturals. The table polynomial then has that mass as its degree. Use [the distinct-point analysis](I0251-low-products.md) under the same fixed-source assumptions.

For a given slot bind all 64 roots and the final occurrence state, then draw a six-coordinate point. Leave these axes in every layer of the 17-level product descent. Unlike an always-active shifted word, the slope of each leaf in the pole coordinate depends on a bit. Contracting the copy axis before the last multiplication would require a private sibling correction. The final claim instead gives one linear functional of the bits with a publicly interpolated pole.

## Four planes

Write i = f + 1,024 h, j = d + 8 p, t = h + 128 d. The rows of each 1,024 by 1,024 plane p are indexed by f, the columns by t. In this order the final table read minus one has coefficient

    eq(rₚ,p) [ (z − 1) A(f) B(t) − f A(f) B(t) − 1,024 A(f) h B(t) ],

with A and B the equality vectors for the corresponding product-tree coordinates. Extend the two weighted vectors f A and h B before evaluating at the trace point. The difference from multiplying two extensions is detectable even on one bit. The public mass weight is 2^(8 p) 2^d.

Bind the table transcript to the slot's first trace message. Independently mix the read, the mass equation and four bit tests under a fresh random cell point with the prior trace equations. Each individual variable still has degree at most three in these terms. Add four physical reads at the same feature and time point. Use the 200-polynomial [plan](../../bench/akita-opening-chain/results/binary-trace/plan.log) and check the widened sparse response.

## Scope

A recipient should need no histogram, externally trusted histogram digest or product roots. Derive the comparison seed without a public count digest, and recover the occurrence roots directly from the received plane roots. Archive independently produced histogram controls for cross-checks. Keep the separation between proving the trace equations and proving all of integer inference. Check actual costs on the 24-request input. No hiding property for the counts is assumed.
