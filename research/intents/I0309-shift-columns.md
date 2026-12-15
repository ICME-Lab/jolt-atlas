---
id: I0309
from: [I0001, I0053, I0119, I0168, I0253, I0265, I0266, I0303, I0305, I0306, I0307, I0308, F2155, F2156, F2158, F2165, F2171, F2176, F2177, F2178, F2179, O0113, O0121, E02468]
keywords: [binary minor, Q10, low-bit weights, signed basis, capacity, registered image, common shift, independent box]
---

# Do real weight columns leave room for a shorter shift product?

First test how closely the [rank certificate](I0307-shift-rank.md) and [mass certificate](I0308-unit-windows.md) approach the occupied length of the [digit action](I0306-digit-axis.md). Next ask whether the actual signed catalog preserves any advantage over the unexpanded weights. Look at two kinds of public coefficients. A vocabulary projection can use an explicit integer row. An evaluation of a matrix at a public point can use the field-valued equality weights on its input axis. Neither application assumes that an arbitrary intermediate activation is public.

## A lower bound from the fixed model

For a group of s rows let A be the span of the columns with the balanced weight digits kept separately within each row. Let t be the column rank of the original integer matrix in that group. Computing two ranks over the rationals could be expensive. If the same columns reduced modulo two have ranks a₀ and t₀, each rank exposes a minor with odd determinant. Thus a₀≤dim A and t₀≤t. Apply F2165 over the rationals to conclude

    occupied dimension ≥ a₀ + (e−1)t₀

for the chosen groups, with e input digits moving under one negacyclic shift, using integer linear decoding. This does not apply F2165 in characteristic two, where −1=1. A coefficient representation using other linear relations can change a₀. Splitting a balanced degree into units at distinct positions preserves a map back to each original digit as long as the copies are identified separately. Require independent decoding per group before adding the bounds.

The upper comparator is a consecutive short expansion for each row. Calculate both the length with one copy ignoring the mass test and the shortest length with actual copy capacity. Also calculate the global mass obstruction. These counts ignore final padding. Even if the gap is small, consider changing radix, shift, activation domain, sharing between groups and the layer schedule.

## Which registrations are being compared?

For one box with N=⌊32767/c⌋ and d weight digits take a common maximum number k of copies. Include every copy across the whole family for this regular comparison. Let R be the next power of two at least d+e−1. At n rows, m columns, L layers and a catalog with D, P and ρ denoting the ring dimension, positions per block and image rows, the charge for one dense base image per column and occupied block segment is

    8 Dρ m L k ⌈nR/(DP)⌉ bytes.

This shares the base images across identical copies of the computation at the same inner-map positions, including separate public input components. It does not share distinct output copies of the signed expansion. When a block contains several layers, assume an independent input for each layer. Even if the inputs are different, the block image is the sum of the products for its parts. For a common terminal point on the feature axis there may be fewer distinct actions. Compute its price separately. Charge image disclosure, the padded signed source, the opening of the registration and access to the real weights wherever needed.

Use the selected 16-bit inner basis and the original admissibility policy for validation. The [first screen](I0305-head-images.md) showed why allowing the ordinary planner to choose another decomposition can invalidate this identity. A validated catalog alone leaves the actual image action, activation authentication, application reductions and security argument open.
