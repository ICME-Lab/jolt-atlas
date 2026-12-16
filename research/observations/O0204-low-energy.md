---
id: O0204
from: [I0146, I0147, I0161, I0491, I0492, F3338, F3339, F3340, F3341, F3342, F3343, F3344, O0005, O0007, O0203, E03494, E03495, E03496]
keywords: [Q10, signed residual, low energy, sparse endpoints, proof sizing, integer normalization]
---

# The original high directory rarely needs an exact low endpoint

Use the [unchanged ten Q10 inputs](O0203-short-rectangle.md). Check all 57 X planes on each, including both endpoints. The [stage audit](../../bench/akita-opening-chain/results/low-energy/steps.csv) recomputed their energy from the low part and the high corrections. It found 298 sites at |H|≥112 and nine steps at |ΔH|≥96. The union of the former and both ends of the latter has 310 sites out of 493910016. All checked gains and outputs meet the [arithmetic hypotheses](../intents/I0492-low-energy.md). The public directory can identify every address.

For p1001 with 1024 positions and 1001 predictions, 27621 rows have a nonzero state high. There are 51 marked lows. With the 2048 by 384 filters all 114 planes passed the one trial. The old 239075328 live range occurrences for normalization become 119537664 for the two residual words plus at most 51 dedicated low checks. Direct public transmission of all 114 lists takes 1108536 bytes. Sending 41 bits for each additional energy and 16 for each marked low adds 1133277 bits. The total increment rounds up to 1250196 bytes before flags, authentication and framing. Across all ten requests that filter needs three exact plane fallbacks. Counting an extra occurrence for every marked low even if checked elsewhere, the aggregate bound changes from 1975640064 to 990966070.

The [counts](../../bench/akita-opening-chain/results/low-energy/costs.csv) precede any extra product for keeping the responses private. They exclude unchanged public inputs and opening work. The [scan](../../bench/akita-opening-chain/research/low-energy/README.md) checks trajectories and code lengths. There is no full proof or measured speedup here.
