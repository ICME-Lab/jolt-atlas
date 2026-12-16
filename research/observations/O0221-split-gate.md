---
id: O0221
from: [I0392, I0397, I0417, I0424, I0442, I0480, I0482, I0483, I0509, I0510, F3013, F3015, F3436, F3437, F3438, F3439, O0159, O0196, E03593, E03595, E03596, E03598, E03600, E03601]
keywords: [Gated DeltaNet, recurrent precision, gate splitting, integer innovation, small gate, coordinate keys, paired remainder, fixed clocks]
---

# Adjusting the divisor restores the coordinate gate but can lose weak writes

Use the four [matched clocks and coordinate inputs](O0196-prime-innovation.md) at 4096 steps and 128 values per step. Preserve every cutoff at exponent distance 9. The [integer replay](../../bench/akita-opening-chain/research/split-gate/README.md) compares the real recurrence without innovation rounding and the prime control to the changed arithmetic. Reproduced all 48 prime query RMS and peak code checks. The write is the actual added state component. The visible query is in the original input units. Innovation codes by themselves use different units.

| Rule at g=16 | Write RMS | Query RMS | Query peak | Weak query RMS | Hard query RMS |
|---|---:|---:|---:|---:|---:|
| Prime | 0.009149 | 0.019905 | 0.061889 | 0.008726 | 0.005670 |
| Nearest split | 11.979467 | 11.095750 | 60.556232 | 0.233411 | 0.001919 |
| Paired split | 11.979469 | 11.095749 | 60.556232 | 0.233412 | 0.002043 |
| Finer drive | 6.854309 | 6.410170 | 44.153554 | 0.233412 | 0.002043 |
| Adjusted divisor | 0.011835 | 0.019768 | 0.073527 | 0.233411 | 0 |
| Rational divisor | 0.016866 | 0.017963 | 0.109460 | 0.479029 | 0 |

The first three metrics [pool](../../bench/akita-opening-chain/results/split-gate/summary.csv) all half and varied patterns at this gain, each with an equal number of sites. The weak and hard controls each use a repeated single coordinate and respectively a constant unit drive at gate 1/256 or alternating ±4096 at full gate. The [adjusted gain](../../bench/akita-opening-chain/results/split-gate/gates.csv) has worst absolute difference below 5.984·10⁻⁸ from the intended gate on a full coordinate. The unscaled rational procedure gives a zero query on every weak site. The paired and independent splits have nearly identical aggregate errors, so the coarse gate dominates these cases.

The adjusted ordinary two-channel remainder map fails on 25736 of 2097152 pooled pairs and 258176 of 1048576 weak pairs. Actual adjacent remainders have structure. The [full records](../../bench/akita-opening-chain/results/split-gate/integer.csv) also give gains 1 and 4 and the individual clocks. These are synthetic trajectories. The results do not address general direction error, predictions, language-model quality, an end-to-end prover or an exact proof of the rational alternative.
