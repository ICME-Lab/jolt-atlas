---
id: O0360
from: [I0406, I0432, I0658, I0665, I0666, I0668, F3871, F4557, F4559, F4571, F4576, O0359, E04735, E04739, E04741, E04742]
keywords: [BF16, fixed-point quantization, exact response, three-bit grid, mass simplex, rounding discrepancy, output equivalence, counterexample]
---

# Larger coefficient errors can preserve every rounded output

[Reproduce the enumeration](../analysis/transfer/dyadic_rows.py) with `python3 -B analysis/transfer/dyadic_rows.py` in the research directory. The example was selected to separate the methods. This is a finite calculation on one operator with no trained model or device.

## Arithmetic

The target weights are R/128. All 12 numbers are exactly representable in BF16. The script also checks that each exact binary32 representation has its low 16 bits zero. The input x is a nonnegative integer row of mass eight. Interpret x/8 as the normalized row. Round each exact weighted mean to quarters, ties toward positive infinity. Compare the resulting integer codes

    reference     floor((Σᵢ xᵢRᵢⱼ + 128)/256)
    candidate     floor((Σᵢ xᵢWᵢⱼ + 32)/64)     for weights W/32.

The weight precision is specified separately from accumulation. The reference uses exact arithmetic and one final rounding. It makes no assumption that an arbitrary sequence of BF16 additions implements that sum.

| Input i | Rᵢ₁ | Rᵢ₂ | Rᵢ₃ | Bᵢ₁ | Bᵢ₂ | Bᵢ₃ | aᵢ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | −140 | 83 | −7 | −4 | 3 | 0 | −3 |
| 2 | 108 | −123 | 80 | 3 | −4 | 2 | 3 |
| 3 | −121 | −129 | −123 | −4 | −4 | −4 | 1 |
| 4 | −125 | −131 | −124 | −4 | −4 | −4 | 0 |

Use t=(0,1,−1) and Wᵢⱼ=8Bᵢⱼ+aᵢ−tⱼ. The main array B fits signed three-bit codes. The four row offsets and three column offsets are extra. At this small size omitting their cost would be especially misleading. The [shared division](../Akita/AxisGrid.lean) has one three-bit low remainder for the row and one three-bit high remainder per output in place of a six-bit remainder per output. This alone does not establish a saving in the number of range checks or proving time.

## All 165 rows and 495 output cells

| Candidate | Maximum absolute weight error | Differing cells | Differing rows |
|---|---:|---:|---:|
| Nearest Q5, no coefficient ties | 1/128 | 8 | 8 |
| Proposed grid including offsets | 3/128 | 0 | 0 |

For each output, intersect the intervals of biases that allow the nearest Q5 weights to agree with the reference on all rows. The resulting intervals are [32,31], [32,31] and [33,32]. They are empty. Any maximum error strictly below 3/128 forces precisely the nearest Q5 choice, since all target numerators are integers congruent to 0, 1 or 3 modulo four. The structured candidate therefore attains the smallest possible maximum error among all Q5 matrices preserving these responses, even when a separate bias per column is allowed.

With the original bias fixed, there are 256 possible integer matrices at error at most 3/128. Two preserve every output. One admits the required row and column residues at stride eight and it preserves every output. The first two rows and first two columns give an alternating contrast of magnitude 112. By [F3871](../Akita/AxisOffsets.lean) divided by the stride, the stored interval must have width at least seven. The proposed B attains that width. The enumeration checks residue consistency using differences against the first row. All four-term integer contrast intervals have width at most four, so the search-free test of [F4576](../Akita/ContrastBoxes.lean) also applies.

## Control at the coarse step

Allow arbitrary coefficients of step 8/32 plus any constant offset and any common bias within each output column. The mass condition absorbs the constant into the bias. On column one the four corner answers, evaluated at x=8eᵢ, are (−4,3,−4,−4). Both (0,6,2,0) and (1,6,0,1) have weighted corner score ten, but their required answers are two and one. Such a coarse column cannot give both. The script gives analogous pairs for columns two and three. This comparison isolates the useful row-dependent part of the offset.

The uniform range of the weight error, multiplied by the mass, fails a rounding-margin test on every column. Retaining the association between the error and the rounding remainder succeeds everywhere. A real layer can have more inputs, a different distribution, additional consumers of the unrounded product, or no appropriate mass invariant. This example gives no estimate of how often the construction succeeds.
