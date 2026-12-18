---
id: O0364
from: [I0666, I0668, I0669, I0670, I0671, I0678, I0681, F4559, F4579, F4595, F4715, F4716, F4717, F4722, F4726, F4727, O0360, O0361, E04801, E04802, E04803, E04804, E04806, E04807, E04810]
keywords: [BF16, exact response, arbitrary integer bias, normalized symbol, dyadic precision, common low word, mass sensitivity, centered error]
---

# All integer columns at five precisions on the selected example

Run `python3 -B analysis/transfer/dyadic_family.py` from the research directory. The [enumeration](../analysis/transfer/dyadic_family.py) keeps exactly the target matrix R of [O0360](O0360-dyadic-rows.md) and compares each column on all nonnegative integer rows x with positive mass M. In contrast to [the single candidate](O0361-dyadic-masses.md), each M and column receive their own choice of integer symbols w and bias s. The comparison is between

    floor(Σxᵢ(Rᵢ+16)/(32M))     and     floor((Σxᵢwᵢ+s)/(gM)).

Thus s=0 includes the usual half-unit offset in the symbols for even g. With g=8, w=W+4 in the notation of O0360. A translated column and compensating bias give the identical numerator. Count each by the unique representative with 0≤s<M, adding ⌊s/M⌋ to each original symbol. Distinct feasible biases on the same normalized column count once.

## Jointly feasible positive masses

Every entry lists all M for which all three columns are exact on the full simplex. The two rightmost columns allow arbitrary biases.

| g | s=0 | Arbitrary s | Matched differences | One low word |
|---:|---|---|---|---|
| 1 | 1 | 1,2 | 1,2 | 1,2 |
| 2 | 1,2 | 1–4 | 1–3 | 1,2 |
| 4 | 1–4 | 1–5,7 | 1–4,7 | 1–4,7 |
| 8 | 1–8 | 1–8 | 1–4,7,8 | 1–4,7,8 |
| 16 | 1–8 | 1–9 | 1–8 | 1–4,7,8 |

Matched differences means the vector (wᵢ−w₁) mod g is the same across columns. One low word requires (M w₁+s) mod g to agree as well. Indeed the numerator is M w₁+s plus the weighted sum of the differences. The corner at 1 and one unit moved to each i test both conditions. Matching differences alone may require a new carry into the high word.

At mass eight the counts are particularly restrictive.

| g | Exact normalized matrices | With matched differences | With one low word |
|---:|---:|---:|---:|
| 1, 2 or 4 | 0 | 0 | 0 |
| 8 | 51 | 1 | 1 |
| 16 | 112,728 | 2 | 1 |

The sole g=8 solution with matched differences is precisely the [three-bit main grid with offsets](O0360-dyadic-rows.md). Its three bias intervals are singletons at zero. At g=16 this solution doubles and permits s in {0,1} in each column, with the same choice across columns for a common low word. The only other matrix with matched differences has columns (−62,62,−55,−56), (48,−52,−57,−58), (4,48,−53,−54) and biases (1,3,1). Its low words disagree even at the first corner.

## Before and after rounding

For g=8, the error numerator is Rᵢ+16−4wᵢ. Its range is unchanged by a constant shift. On the full simplex the largest and smallest weighted mean errors before rounding occur at corners. With a real offset free to recenter, the best maximum absolute error is half this range, in units of 1/128. Without any response constraint the smallest range is the shortest integer interval covering the four residues modulo four. Its left endpoint can be taken modulo four. The exact response test instead uses the allowed integer bias.

| Column | Smallest range without response constraints | Smallest range preserving all outputs at M=8 | Exact symbol vectors |
|---:|---:|---:|---:|
| 1 | 1 | 3 | 17 |
| 2 | 2 | 4 | 3 |
| 3 | 1 | 4 | 1 |

Even an optimal recentering of the pre-rounding objective cannot make a minimum-range column preserve all outputs here. No inference quality or proving time is measured by this result.

## How the infinite mass range is covered

Apply [the corner and cut bounds](../intents/I0681-shared-residue.md). Put r=R+16 and cᵢ=⌊rᵢ/32⌋. Each wᵢ is between g cᵢ and g cᵢ+g−1. On an increasing edge i to j set D=rⱼ−rᵢ and V=wⱼ−wᵢ. The first passing integer amount for a threshold k from cᵢ+1 to cⱼ is a=ceil(M(32k−rᵢ)/D). The candidate crosses there exactly when

    gMk−Mwᵢ−Va ≤ s < gMk−Mwᵢ−Va+V.

The endpoint labels ensure V>0. When the labels agree, both means stay in their common cell. Intersect the intervals for every cut on every edge and then for every remaining support. The script independently checks the mass-eight results by direct enumeration of all corner-compatible columns against the 165 rows.

The table gives the first excluded mass from one sufficient edge bound per column. With at least two cuts and 32 not dividing gD, take the ceiling of 2DV/((cⱼ−cᵢ−1)|gD−32V|), maximize over the admissible spans and minimize across eligible edges. F4716 excludes every larger mass too.

| g | Column 1 | Column 2 | Column 3 |
|---:|---:|---:|---:|
| 1 | 25 | 27 | 23 |
| 2 | 78 | 78 | 32 |
| 4 | 185 | 120 | 73 |
| 8 | 544 | 224 | 240 |
| 16 | 549 | every M | 240 |

At g=16 all rᵢ in column two are odd. Its universal solution is wᵢ=⌊rᵢ/2⌋ with s=⌊M/2⌋ by F4726. Only M≤9 needs the full biased search in that column because column one excludes every higher joint mass. For s=0, F4717 with the largest cut determinant at each pair bounds this column by M<215. At g=8 the edge-only search on column one still passes at M=139, whereas full agreement is impossible there at every M above eight. The analytical bounds delimit an exact finite search. They are not estimates of the largest successful mass.
