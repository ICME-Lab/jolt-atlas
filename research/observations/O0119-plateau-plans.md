---
id: O0119
from: [I0290, I0291, I0292, I0293, F2017, F2027, F2028, F2030, F2039, F2043, O0101, O0116, E02386, E02388, E02397, E02412, E02414]
keywords: [Qwen3, Q10, causal attention, residual multiplicity, plateau, clipped attention, Akita, signed byte, witness size]
---

# The least storage and the fewest Akita digits occur at different widths

The [replay and planner](../../bench/akita-opening-chain/research/plateau-plans/README.md) use nine Q10 inputs of 54, 216 or 1024 positions and a separate 40-head clipped shape. The [per-head controls](../../bench/akita-opening-chain/results/plateau-plans/heads.csv) reproduced all seven archived statistics on 4032 heads. The three encodings at 8, 9 and 10 bits recovered the uncompressed exponential label on every one of 1656937408 recomputed cells. The [summaries](../../bench/akita-opening-chain/results/plateau-plans/summary.csv) give 3332224 marked maxima plus one unmarked tie. The inputs include overlapping prefixes.

## Where a byte suffices

The largest gap of 761179291 fits the four-window W8 choice. Seven inputs attain the entire tile bound 128·2²⁰ in the chosen mirror. Using a strict upper bound at that value would lose honest inputs. Across all [63 windows](../../bench/akita-opening-chain/results/plateau-plans/windows.csv), the largest count reached 307. A separate cap at each window maximum left every count within 255 of the cap. Thus the signed offset in [I0292](../intents/I0292-deficit-lookup.md) needed no correction. A direct low byte in W8 would have required 14963 to 17109 positive carries on each long input. The cap is a representation choice for the prover. It needs binding, and a wider alternative is necessary for arbitrary inputs.

## Counts with a full histogram

[The independent minima](../../bench/akita-opening-chain/results/plateau-plans/minima.csv) range over 233 valid plans for 37 shapes. Every row prices the full honest multiplicity bound. A displayed row can use different catalogs in different columns. The last column adds one recipient's small table to the estimated commitment and opening payload. The values exclude the other application checks.

| Shape | Width | Source bytes | Inner digits | First + recursive entries | Recipient bytes |
|---|---:|---:|---:|---:|---:|
| Q10 54 | 8 | 13631488 | 13631488 | 5382272 | 80119 |
| Q10 54 | 15 | 2097152 | 2097152 | 2831872 | 597314 |
| Q10 216 | 8 | 28311552 | 28311552 | 7467136 | 80349 |
| Q10 216 | 9 | 44040192 | 22020096 | 6698368 | 84331 |
| Q10 1024 | 8 | 255852544 | 255852544 | 18017024 | 83460 |
| Q10 1024 | 9 | 494927872 | 247463936 | 19236480 | 87558 |
| Q10 1024 | 11 | 473956352 | 236978176 | 21192960 | 112134 |
| Clipped 24 × 1024 | 12 | 1094713344 | 553648128 | 34358784 | 145135 |
| Clipped 24 × 1024 | 16 | 1010827264 | 511705088 | 37838592 | 1128172 |

With [observed caps](../../bench/akita-opening-chain/results/plateau-plans/capped.csv) and 20 variables the W8 sources occupy 5242880, 19922944 and 243269632 bytes in order of increasing Q10 length, with 16 additional bytes in caps. This still loses on storage at length 54 against the full W15 choice. No separate opening price was computed for these shorter allocations.

The [clipped endpoints](../../bench/akita-opening-chain/results/plateau-plans/clipped.csv) test 16760837 cases for each of five widths. The plan uses full gap coverage for this setting. There are no measured clipped frequencies in this comparison. Neither workload has a prover time or a full packet prediction here. Account separately for aligned reads, rational reductions, extra tile occurrences, the varying terminal costs in [O0118](O0118-dual-evaluation.md) and the score and value transposes.
