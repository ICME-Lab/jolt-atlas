---
id: I0593
from: [I0178, I0588, I0589, I0592, F0837, F0838, F1017, F1018, F1019, F1020, F1022, F3932, F3964, O0048, E04183, E04204]
keywords: [GKR, pole moments, H100, compressed word, parent level, checkpoint, signed magnitude, 16-bit word]
---

# Can the paired pole tree omit its first product level on the GPU?

[The earlier M3 result](../observations/O0048-opening-peaks.md) favored retaining the products for speed. In the current [paired layout](I0588-pole-axis.md) the two copies share all words. The pole is the last variable. Both old endpoints are bound at the start of the next sumcheck. These conditions change the cost of regenerating the missing layer.

For two pairs a,c, their difference of products at z is ΔP − zΔS where ΔP is the difference of word products and ΔS the difference of sums. For four such pairs in one aligned group the curvature is quadratic in the pole. Aggregate the constant, linear and quadratic terms using the same suffix with the pole coordinate omitted. Combine them with the known first two pole moments. Check the signed bounds before selecting a GPU representation. An intermediate result can be near 2⁶⁴.

On the way up, write the four-word products for both poles. On the way down, regenerate the folded pairs after the first challenge and consume them in the next normalized message. Keep the two actual pole slices until the terminal step. Check storage bounds for the final two values when reusing the smaller heap. Test byte equality on the complete device packets. Shrinking this heap only matters for total memory if it is on the critical allocation path.

[The paired curvature](../Akita/PairCurve.lean) is valid for either pole ordering when the high bit and interpolation weight agree. The measured [H100 pass](../observations/O0296-pair-curve.md) recovered a small amount of time. The large transient peak did not move. Investigate more radical changes to product range proofs before pushing a deeper checkpoint.
