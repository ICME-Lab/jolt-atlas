---
id: O0369
from: [I0684, I0695, I0696, I0697, F4936, F4940, F4946, F4951, F4956, F4966, O0367, O0368, E04937, E04938, E04939, E04940]
keywords: [address decoding, shared direction, endpoint frequency, synthetic scale, grouped bit outputs, worst case]
---

# Three words under arbitrary and required decoding

Run `python3 -B analysis/transfer/coupled_direction.py` in the research directory. The [test](../analysis/transfer/coupled_direction.py) uses exact signed integers and the [same 512 rows](O0367-shift-cell.md) and [five in-band controls](O0368-near-ratio.md) as the previous tests.

## Small rectangles

Use H=3, b=1 through 7, two ordinary high indices and two low values. Put W=2ᵐ+3b. Take all positive a coprime to b with W<2⌊(a−1)/2⌋+1≤2W, and E in {−1,0,1}. Take D in [8b,9b) satisfying b∣aD+E and N=(aD+E)/b. Choose the smallest K satisfying the displacement bound. Across 228 plans all 76,224 word triples gave integral sources with the signed edges. Restricting to |h|≤3 gave exactly the same 11,253 distinct pairs summed over plans as direct rounding. These included 177 short ties. Every required pair round-tripped.

## Original band

Use H=8208, K=2^(18−m), b the least passing denominator, the ordinary translation and both endpoint translations from [I0697](../intents/I0697-coupled-direction.md). All 524,288 coordinates of the 512 synthetic rows used ordinary codes. Of the five controls, the tie row used the lower copy 1,024 times, and the two strict rows used only ordinary codes. Positive and negative perturbations used the lower and upper copies (509,510) and (510,509) times respectively. All round trips and both moment checks passed. For each of the 517 rows sample 1024 independent 16-bit triples with Python Random seed 4966. All 529,408 extra words passed integrality, edge and raw direction checks. The 48,610 at |h|≤8208 also passed direct rounding and the 2⁴⁴ input cap.

| Quantity on 512 rows | Minimum | Lower middle | Maximum |
|---|---:|---:|---:|
| Denominator | 44 | 6239 | 16151 |
| Binary word width m | 6 | 13 | 14 |
| Largest possible absolute direction before the energy test | 118136 | 183123 | 274535 |
| Span divided by b, rounded down to six decimals | 1.015873 | 3.493302 | 4.799230 |
| Capacity left after paying the comparison width and span | 82795 | 145989 | 241567 |
| Additional binary returns from u | 4 | 11 | 12 |
| Contiguous blocks from u at the original capacity | 1 | 2 | 4 |

For the last line partition bits 2 through m−1 of r, keeping the first two bits, the final stride, the original m and K. For a block of length d starting at bit i, use one value in [0,2ᵈ) with step δ(2ⁱ), at a span price (2ᵈ−1)|δ(2ⁱ)|. Minimize total span for each block count by prefix dynamic programming. Take the smallest count that fits. This gave 81, 283, 140 and 8 rows at one through four blocks, summing to 1099 blocks across the 512 plans versus 5512 individual bits. The comparison only tests span feasibility. The round trips used binary steps. No shared-table cost, trained model distribution, proof size or GPU time is inferred.
