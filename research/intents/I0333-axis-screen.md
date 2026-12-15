---
id: I0333
from: [I0001, I0125, I0184, I0266, I0278, I0329, I0331, I0332, F2326, F2333, F2338, F2341, F2342, O0001, O0117, E02561, E02562]
keywords: [Qwen3-0.6B, exact zeros, nested labels, scalar potentials, Walsh pair, empirical distribution, translated quadratic, arithmetic screen]
---

# Do inexpensive populations put enough causal pairs on the zero side?

Preserve the exact Q10 computation of the [nine public cases](../observations/O0001-attention.md). For each layer and head take all real positions, including all positions as the key population. Each head has 128 channels. Use the original rotary pairs a,a+64. Perform four deterministic tests. Work at scale four on the original integer scores.

- On the original channels use twice the [sorted charges](I0332-sorted-axes.md).
- On every sum and difference pair use the sorted charges directly. The transform itself supplies the second factor of two.
- On each of the 64 pairs use the smaller total of these two charges. Keep the original on equality. This is optimal for that total among all 2⁶⁴ basis choices, with no claim of optimal causal coverage.
- Use 2Σ(q²−2qz) and 2Σ(k+z)². Take the nearest integer z to the mean of q minus the mean of k in each channel. The excess is 2Σ(q−k−z)². This reference requires no nonlinear table of sorted charges. Check its own observed integer widths.

For each procedure compare Aᵢ=4(mᵢ−63·2²⁰)−Σf and Bⱼ=Σg. Count causal pairs with Bⱼ≤Aᵢ and compare with the actual number of vanishing exponentials. Check also outward rounding with grid intervals 4·2²⁰ and 4·16·2²⁰ anchored at the least Bⱼ. Keep the original maximum and count all attaining positions. [F2343–F2346](../Akita/AxisScreen.lean) justify the quadratic, basis selection and grids. The upper bound is valid on all pairs. The causal mask only affects which savings count.

Count separately the active queries and keys with at least one omission. A favorable address comparison deducts six bytes for three 16-bit slack words per active axis endpoint from one or two bytes removed per omitted pair. The fourth digit can be virtual given the other three and the authenticated linear expression. This comparison waives the range reads, the table or quadratic reductions, the selected basis, public labels, public charge descriptions, opening geometry, compaction costs and any privacy requirement. It does not predict Akita runtime. Check whether the benefits are concentrated in particular heads and how the total changes when choosing a method independently per head or retaining all pairs.
