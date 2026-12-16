---
id: O0191
from: [I0412, I0425, I0435, I0457, I0474, I0476, I0477, F3252, F3259, F3264, F3265, F3266, F3267, F3268, O0189, O0190, E03381, E03382, E03386, E03387, E03388, E03389, E03390, E03391, E03392, E03393]
keywords: [Qwen3-0.6B, Q12, lattice rounding, modular Gram, energy wrap, low-bit correction, attention probability, singular direction]
---

# Two ways to retain Q12 scaling on the 129 heads above the original bound

On the [original matrix screen](O0189-raw-head.md), compare three choices on the 129 affected heads. Mixed uses the previous Q10 or Q11 weights there. Full keeps the direct Q12 entries. Lattice changes individual Q12 entries to force an integer norm congruence. Weights for the other 543 heads remain Q12 in all three. [The plan](../../bench/akita-opening-chain/results/norm-lattice/plan.csv) uses the first passing lattice after recomputing its actual energy cap.

| D | Heads | Changed Q12 entries | Of which half ties |
|---:|---:|---:|---:|
| 2 | 40 | 20,422 | 20,422 |
| 4 | 39 | 1,099,479 | 547,972 |
| 8 | 49 | 2,432,577 | 666,820 |
| 16 | 1 | 69,411 | 12,569 |

Across the 16,908,288 affected matrix entries, RMS weight error in Q12 units is 0.279154 full, 0.429188 lattice and 0.874229 mixed. The exact alternative needs a second projected norm or equivalent. Its correction matrix has 9,740,439 nonzero entries, all of magnitude one or two. The maximum bound on |C| is 2,006,911,388,190,735,360. The extra K check takes 57–60 signed bits per affected head row. This is at most four ordinary range words on 129 of 672 heads, without pricing their authentication. The [tables](../../bench/akita-opening-chain/results/norm-lattice/tables.csv) have 14,047 full intervals before splitting at P and 4P, and 14,297 and 13,971 intervals on the two lattice parities.

## Actual attention inputs

Use the [same frozen p1001 states and local reference](O0190-head-cells.md). Fixed takes ν from the maximum admitted energy. Switch uses min(ν,7) when k≤7 and ν otherwise. Every treatment includes all 235,110,400 causal pairs and uses the same r20 probability policy. The 98 affected query heads include queries paired to any affected key.

| Treatment | Score RMS in units of τ | Mean TV, all | Mean TV, affected | Maximum shifted address |
|---|---:|---:|---:|---:|
| Mixed fixed | 0.064601 | 0.013669 | 0.009811 | 117355 |
| Full fixed | 0.064700 | 0.013557 | 0.009298 | 117355 |
| Lattice fixed | 0.064843 | 0.013616 | 0.009567 | 117355 |
| Mixed switch | 0.064256 | 0.013590 | 0.009595 | 117390 |
| Full switch | 0.063810 | 0.013486 | 0.009119 | 117390 |
| Lattice switch | 0.063904 | 0.013517 | 0.009262 | 117390 |

There are 13,333 full head rows with k>7 and 13,335 lattice ones, compared with three mixed. No R reached P. [Scores](../../bench/akita-opening-chain/results/norm-lattice/scores.csv), [coordinates](../../bench/akita-opening-chain/results/norm-lattice/coordinates.csv) and [summary](../../bench/akita-opening-chain/results/norm-lattice/summary.csv) record the full range of results.

## Synthetic large inputs

Take both signs of a leading right singular vector of W diag(g) scaled by 2²¹ and rounded to integers. Apply the same hidden normalization. Of 258 cases, 162 reached R≥P and 26 reached 3P. Maximum R was 70,708,621,296,652,665,952 with direct Q12. The [stress test](../../bench/akita-opening-chain/results/norm-lattice/stress.csv) verified all true K labels and rejected 1,016 alternative integer energies at the same field residue that met the distance and class tests. The canonical lattice quotient returned the correct cell on all 258 cases of its own arithmetic. These inputs were constructed to exercise the lift. They were not observed in inference.

See [I0477](../intents/I0477-norm-lattice.md) for the conditional soundness argument and [commands](../../bench/akita-opening-chain/research/norm-lattice/README.md) for the numerical checks. There is no full proof cost or answer-quality result here.
