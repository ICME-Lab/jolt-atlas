---
id: O0359
from: [I0129, I0577, I0665, I0666, F3871, F4554, F4557, F4558, F4559, F4560, E04728, E04732]
keywords: [synthetic matrix, exact INT8 product, CRT window, matching lower bound, arithmetic progression, mass constraint, integer accumulator, common low word]
---

# Separating a residue decoder from a decoder that keeps the accumulator

Run `python3 -B analysis/transfer/axis_grid.py` in the research directory. [The finite check](../analysis/transfer/axis_grid.py) uses Python integers throughout. It compares different sources of information available for a single matrix product. The first three costs below count one GEMM per complete channel with a modulus from 2 through 256. The moduli in a configuration must be pairwise coprime. This is a restricted case of [§III-A of Mazumder, Calotoiu and Hoefler](https://arxiv.org/pdf/2609.37693#page=2). The integer computation has no floating-point conversion.

## Inputs and claim

For each v from −127 to 127 take three copies of the row

    B(v) = (v,−v,max(−127,2 floor(v/2))),    a = 7.

Add one row B(0) with a=13. Use t=(3,−2,1) and Wᵢⱼ=256 Bᵢⱼ+aᵢ−tⱼ. The input consists of 766 nonnegative integers at most 127 with total 256. For each column compute floor(((xW)ⱼ+2²²)/2²³). All disaggregated comparisons use the same prior h=Σxᵢaᵢ. The fourth method also computes this prior.

The contrast between the extreme rows across the first two columns has magnitude 256·508. By [F3871](../Akita/AxisOffsets.lean) any offset representation of the reduced matrix needs width at least 254. Another contrast has magnitude exactly 256. Thus no larger common integer stride works, even if the storage width is unbounded.

With the extra row unused, h=1792. Every u from −32,512 to 32,512 occurs as (xB)₁. Split u into 256q+r by Euclidean division, put 256−r units on level q and r on level q+1. Three copies suffice for each level. The exact first projection is 1024+256u and the rounded outputs include −1, 0 and 1. The check tests all three columns for each of these rows and for another 128 rows varying the extra coordinate. For any allowed input the mass bound keeps each reduced product within the same interval.

## Results

| Decoder and required domain | Count | Sufficient moduli or computation |
|---|---:|---|
| Raw residues, enforce the full integer interval at fixed h | 4 | 256, 255, 253, 251 |
| Raw residues, use the true progression at fixed h | 3 | 255, 253, 7 |
| Reduced product residues at fixed h | 2 | 256, 255 |
| Full accumulator, append a to B | 1 | One multiplication by a 766 by 4 matrix |

The full interval is a deliberately conservative obligation. Its width is 256·65,024, more than 256·255·254. For the progression, the maximum effective period for two raw channels is 64,515. At the maximizing pair 253 and 255 the indices −32,512 and 32,003 alias with different answers. [F4554](../Akita/ResidueQueries.lean) excludes every smaller effective period as well. One reduced channel is too small, while 256·255 exceeds 65,024.

The last line uses small representatives directly and never discards the high bits of an accumulator. Even the bound 766·128² fits signed INT32. It includes one extra output column for h. The arithmetic identity gives one common 8-bit remainder and three 15-bit remainders in place of three 23-bit remainders. If each independent range up to 16 bits costs one check this would give four checks in place of six. A concrete system also has to authenticate the offset relation, bound output words, lift modular equalities and pay for the width of the extra column.

Other ways of encoding the operands, reusing outputs across columns, accessing unreduced sums or changing the allowed prior are outside the lower bounds. Neither the input distribution nor the small synthetic dimensions estimate throughput, typical compression, total proof bytes or inference quality.
