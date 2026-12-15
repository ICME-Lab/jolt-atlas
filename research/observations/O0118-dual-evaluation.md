---
id: O0118
from: [I0220, I0291, I0294, I0295, F2045, F2051, F2056, F2058, F2064, F2065, O0072, O0076, E02399, E02400, E02401, E02402, E02406]
keywords: [transposed evaluation, public denominator, quadratic extension, batched inversion, plateau, verifier, operation counts, Q10]
---

# A faster asymptotic verifier has a shape-dependent crossover

The [arithmetic comparison](../../bench/akita-opening-chain/research/dual-evaluation/README.md) evaluates two public reciprocal terminals on exactly the same live keys. It uses the prime 2⁶⁴−59 with the quadratic generator squaring to two. The scan uses progressions, conjugation and batched norm inversion. The transposed calculation shifts a low polynomial for each pole and reuses the high tree. Both scan the incomplete tail separately. Both make two base-field inversions, or four when there is a tail. Subtractions count as additions. The inverse is counted once, excluding its internal products. Shared mask generation is separate.

## Counts in the two schedules

The [93 comparisons](../../bench/akita-opening-chain/results/dual-evaluation/operations.csv) cover nine square sizes, two Q10 and five clipped layouts with several cutoffs for switching to scalar products. All outputs matched. Below, cutoff one fixes the multiplication schedule. The 256² row represents the earlier 16-bit dictionary. The plateau rows count only ordinary residual windows, excluding the marked key and small address table.

| Shape | Scan products | Tree products | Scan additions | Tree additions |
|---|---:|---:|---:|---:|
| 256² | 660478 | 257078 | 798214 | 1194935 |
| Q10 W8 | 42045438 | 6669112 | 50610182 | 34283069 |
| Q10 W9 | 21026814 | 6642488 | 25305094 | 34248253 |
| Clipped W12 | 6023604 | 2246088 | 7251622 | 11275075 |
| Clipped W16 | 175498 | 254698 | 215350 | 1192331 |

The W8 tree also used 543734 products, 4112320 additions and one inversion at setup. It retained 38912 base elements in its polynomial and factorial arrays. At cutoff four the online W8 comparison instead used 11717842 products and 27328359 additions. Padding in the high tree is substantial for several other examples. The small clipped W16 case favors the scan in both counts at cutoff one. The measurements omit allocations, data movement and any optimization of the rectangular factorization. They do not determine running time.

## Substitution in the previous Q10 statement

For [seven archived cases](../../bench/akita-opening-chain/results/dual-evaluation/replay.csv) the ordinary reader and the replacement returned the same two elements. With the new computation alone each reader accepted the 1001 predictions and performed eighteen point, evaluation and group-order checks. Adding one to either return separately failed at the weighted lookup equation in all fourteen trials. The [input packets](../../bench/akita-opening-chain/results/direct-bins/public.csv) were unchanged. This checks the old terminal at cutoff four on a 256² grid. It does not instantiate the tiled relation or test end-to-end speed.
