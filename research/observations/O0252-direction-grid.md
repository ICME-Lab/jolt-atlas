---
id: O0252
from: [I0001, I0432, I0522, I0523, I0532, I0533, I0534, I0539, I0544, I0545, I0546, F3675, F3676, F3677, F3678, F3679, O0242, O0244, O0248, O0249, E03825, E03828, E03851, E03860, E03861]
keywords: [Qwen3-0.6B, mixed precision, input refinement, sparse grid, signed attention, virtual SwiGLU, value projection, fixed layer, nearest rounding, error]
---

# A second input digit improved the single-step grid on both operators

Use the 1024 fixed p1001 rows at each of 28 layers, original BF16 matrices and h=8 normalized directions from [the earlier comparison](O0249-two-faces.md). Each setting covers 29360128 output coordinates. Pool by summing the squared errors and reference energies across layers before division and square root. Each reference uses those same integer directions, with real folded Up or V and real Down or O. The FFN retains the folded exponent-18 Gate and uses real SiLU there with zero and linear tails. Attention uses the shaped Q/K and real causal softmax. This isolates an update on given states.

Take equal base exponents u for the two matrices, signed refinement steps s,t in bits and label exponent m, so E=2u+m−2. Base uses full H and one digit on each matrix beyond its base. For a [split](../intents/I0546-direction-grid.md) write H=2ʲA+J with A nearest and ties up. For the matrix digit pair i,k use A with resolution m+j−si−tk and J with m−si−tk. Drop negative resolutions and round each retained label independently. The unsigned mass procedure sets one threshold at m+j. Retain the exact signed diagonal at every lower resolution. The raw Gate and Q/K still see full H. Matrix digits are unchanged between arms in a row.

## FFN

All errors in the table are percentages. Trim uses j=6 with the product of both fine matrix digits omitted. Worst is the largest layer-relative error at j=6 with all terms. The [full data](../../bench/akita-opening-chain/results/direction-grid/ffn.csv) include the separate j=0 trim control.

| E | u | m | s,t | Base | j=3 | j=6 | Trim | Worst |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 18 | 6 | 8 | 5,5 | 0.86655 | 0.52175 | 0.49828 | 0.78418 | 1.32724 |
| 20 | 6 | 10 | 6,6 | 0.68447 | 0.29421 | 0.25284 | 0.65493 | 0.84183 |
| 20 | 7 | 8 | 4,6 | 0.38982 | 0.17032 | 0.16259 | 0.22772 | 1.00887 |
| 22 | 8 | 8 | 4,4 | 0.25923 | 0.24488 | 0.24480 | 0.24853 | 0.55700 |
| 22 | 8 | 8 | 6,6 | 0.19838 | 0.07219 | 0.05611 | 0.06952 | 0.26522 |
| 24 | 9 | 8 | 3,3 | 0.25374 | 0.24480 | 0.24475 | 0.24520 | 0.55361 |
| 24 | 8 | 10 | 6,6 | 0.08657 | 0.05442 | 0.05335 | 0.06741 | 0.14647 |
| 26 | 9 | 10 | 6,6 | 0.04003 | 0.02347 | 0.02321 | 0.02542 | 0.07012 |

At E=22 and s=t=6 both splits improved all 28 layers over base. The six-bit split also beat the three-bit one in every layer. The maximum layer error fell from 2.52362% to 0.26522%. The pooled result is near the [earlier three-digit E=24](O0242-level-ffn.md) at 0.0582%. The E=22 split spends additional input precision and uses different labels. Removing the fine product increased pooled error on all ten split grids.

## Attention V/O

Hold m=14. Threshold uses the higher threshold at m+3 with full H and the original label resolutions. The last two columns give the largest layer-relative errors. See [all coordinates aggregated per layer](../../bench/akita-opening-chain/results/direction-grid/vo.csv), [mass diagnostics](../../bench/akita-opening-chain/results/direction-grid/weights.csv) and [all 74 settings](../../bench/akita-opening-chain/results/direction-grid/summary.csv).

| E | u | s,t | Base | Threshold | j=3 | j=6 | Worst j=3 | Worst j=6 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 6 | 4,4 | 2.01367 | 2.06064 | 1.32697 | 1.33209 | 7.54752 | 7.43357 |
| 26 | 7 | 4,4 | 1.03657 | 1.12397 | 0.68515 | 0.69203 | 3.81139 | 3.80473 |
| 26 | 7 | 6,4 | 1.05309 | 1.13944 | 0.60521 | 0.60864 | 2.08613 | 1.41914 |
| 28 | 8 | 4,4 | 0.56712 | 0.71388 | 0.34618 | 0.35563 | 1.91248 | 1.91101 |
| 28 | 8 | 6,4 | 0.57267 | 0.71859 | 0.30326 | 0.31286 | 0.92737 | 0.75282 |
| 30 | 9 | 4,4 | 0.36267 | 0.56541 | 0.17276 | 0.18868 | 0.97987 | 0.98195 |

Across all thirteen changed-threshold comparisons, including j=4 at m=16, the threshold-only control raised pooled error. The split lowered it relative to base in every case. On the six paired grids above, j=3 had lower pooled error than j=6 throughout. On E=28 with s=6,t=4, both improved every layer over base but j=3 beat j=6 on only thirteen layers. The maximum adjusted gap among 728 distinct layer and mass-grid pairs was 117097, the smallest diagonal −19. Coarse mass matrices can have negative entries.

## Arithmetic scope

All 2072 layer results passed the chosen coordinate recomputation. All 280 matched prior digests and bounds agreed. The [table checks](../../bench/akita-opening-chain/results/direction-grid/checks.csv) cover all 231 pairs of exponents through 20. For each output use the smaller of the direct and label-difference bounds. After charging 2^max(0,26−E) the largest bounds were 623673713403262208 for FFN and 65801139787169358 for V/O. Both fit the [prefix criterion](../intents/I0523-folded-prefix.md). See [reproduction](../../bench/akita-opening-chain/research/direction-grid/README.md).

The split can increase the number of upper words even while E falls. It changes the projection and its degree, and may require another certified direction. Test full histories, inference quality and these costs before ranking whole proofs. No token accuracy, acceptance, end-to-end time or causal propagation result follows from the frozen-state comparison.
