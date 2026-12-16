---
id: O0225
from: [I0268, I0397, I0423, I0426, I0442, I0482, I0512, I0514, F1749, F1750, F1751, F3459, F3460, F3461, F3462, O0222, E03612, E03613, E03618, E03619, E03621, E03622, E03624, E03625]
keywords: [Gated DeltaNet, scalar rounding, exact tie, low residue, packed feedback, query sublattice, stride]
---

# Nearly all innovation disagreements in the coordinate replay were ties

Use the [same four clocks and coordinate directions](O0222-pair-clock.md) with cutoff 9. Keep the same drives at every position. Compare the [packed and aligned rules](../intents/I0514-packed-feedback.md) to the dyadic denominator control. The pool combines half and varied gates at gain 16 over 4194304 sites. The weak column uses the persistent unit drive with gate 1/256. RMS uses the same unrounded reference at cutoff 9. Disagreements compare to scalar nearest on each arm's own current numerator and divisor.

| Arm | U disagreements | Of which ties | Y disagreements | Pooled query RMS | Weak query RMS |
|---|---:|---:|---:|---:|---:|
| Dyadic | 0 | 0 | 0 | 0.020085 | 0.008727 |
| 31+17 | 267167 | 267167 | 28598 | 0.009164 | 0.012885 |
| 31 tie | 0 | 0 | 28732 | 0.009163 | 0.012885 |
| 31 exact | 0 | 0 | 0 | 0.009163 | 0.012885 |
| 25+23 | 266664 | 266654 | 32872 | 0.011080 | 0.015796 |
| 25 tie | 5811 | 0 | 34819 | 0.011082 | 0.012425 |
| 25 align | 0 | 0 | 34831 | 0.011082 | 0.015796 |
| 25 exact | 0 | 0 | 0 | 0.010988 | 0.015796 |
| 25 stride | 0 | 0 | 0 | 0.017172 | 0.015800 |

Across all 48 clock, gain and pattern combinations, the unshifted pre-write queries were divisible by b. The two aligned cases (31 tie and 25 align) and the two exact dyadic rectangles matched every active reference innovation. The high part of a query remainder can nevertheless be nonzero. This happened on 4123440 pooled sites at 25 exact. The structured shortcut directly checks the remainder divided by b. The largest raw query energies still require 69 and 43 bits in the two orientations.

At 25 tie the larger fixed shift avoided missed ties but introduced 496896 same-input departures in the weak case. At 25 stride all decisions are exact for the modified divisors, yet 1435583 pooled active innovations differ from the dyadic trajectories. Only 36 of the 256 positive gate values admit the [single-scale exact fit](../../bench/akita-opening-chain/results/packed-feedback/grid.csv) with a=512. Keeping the true variable support incurs a separate range obligation.

See [reproduction](../../bench/akita-opening-chain/research/packed-feedback/README.md), [individual runs](../../bench/akita-opening-chain/results/packed-feedback/integer.csv) and [pooled results](../../bench/akita-opening-chain/results/packed-feedback/summary.csv). A coordinate direction can conceal both angle and residue errors on dense keys. These tests establish no task score, verification time or cost of the weighted histogram.
