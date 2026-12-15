---
id: I0320
from: [I0001, I0266, I0296, I0300, I0301, I0312, I0314, I0315, I0316, I0317, I0318, I0319, F2071, F2072, F2074, F2075, F2243, F2252, F2255, F2260, F2268, F2271, F2275, O0120, E02502, E02517, E02518]
keywords: [coded projection, signed shifts, weighted distance, dynamic range, radix, projection cost, independent verification, Walsh transform]
---

# Does the divided transform pay for its extra readings?

Compare one application projection over S=128 lanes on k positions. Fix one reading of [rank one](I0312-shared-fibers.md) per position before the draw, with the radix factor on the group side. Include each correction position. The task is a full ring equality against the intended projection. Require a miss bound of 2⁻¹²⁹ for a fixed wrong decoded answer. Use at most 2⁴⁰ honest result coefficients and charge at most 2⁻¹³⁶ for any absolute value reaching 32768.

## Equal budgets

- A direct selector samples 31 distinct shifts uniformly with independent signs, giving 2³¹ binom(128,31) choices. [Unit differences](I0296-orbit-projection.md) suffice. Conditional on any support the moment is at most cosh(tc)^(31k) for source bound c.
- Raw Walsh and [divided Walsh](I0319-walsh-padding.md) use independent signed shifts with replacement at each repeated code position. Multiply the whole equation by the divisor. In every field of the required characteristic the distance of this block code equals that of the [unscaled pair](I0317-walsh-distance.md). A nonzero block therefore suffices for [the component bound](I0316-visible-component.md). Choose distance at least 82. An incorrect answer is fixed before the draw, as are all readings, including the unused positions of the decoder.

For a signed box [−U,U] and w planes choose the smallest c≥1 such that (2c+1)^w≥2U+1. This suffices by balanced radix expansion. Within each block of size b use f free slots, divisor d and bounded corrections with absolute sum at most A and squared sum at most B. With l=ceil(k/f) blocks, z=bl positions, use

    E = k c² + l B
    M = max(c,floor(d/2))
    N = floor((min(k,f)c+A)/d).

For the [moment bound](I0318-orbit-moments.md) take rz samples with (M,E/(zM²)) and sz with (N,min(1,bE/(d²zN²))). Each uniform lane sees the mean across S, so the S in total energy cancels. Check each tail bound before accepting an option.

## What is being minimized?

For each original lane and remaining column count (r+s)zw shifted additions, zw log₂ b butterfly outputs and zw exact divisions when d>1. An offline choice stores both sets of entries instead. Explicit transmission charges 16zS bytes per layer for the pre-draw readings. Keeping w projected digits for y other coordinates costs 2wyS bytes per layer. A known zero last free slot may be omitted from the readings and the direct terms. These costs describe distinct stages and need not be simultaneous allocations.

This screen excludes the initial contraction, correction generation at registration, memory layout, images and their authentication, the reduction of the projected equation, the physical catalog, the verifier and challenge derivation. The message size is one way of binding the readings. For the actual application either orientation may require additional channels or a new contraction. The [enumeration](../../bench/akita-opening-chain/research/walsh-rates/README.md) compares constructions under these limits.
