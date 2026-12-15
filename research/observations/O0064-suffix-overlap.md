---
id: O0064
from: [I0196, I0201, I0206, F1323, F1324, F1325]
keywords: [pooled suffix, direct edge, GKR, proof size, Q10, endpoint reconstruction]
---

# Combining two message reductions removes some of the same bytes

On [p1001 with all vocabulary rows](../../bench/akita-opening-chain/results/score-options/options.csv), keeping the full Q10 proof and the same Akita plan, eliminating reconstructible coordinates at interior crossings saved 3,856 arithmetic bytes. Sharing the last 16 rounds of each of [two levels per tree family](../../bench/akita-opening-chain/results/score-options/tails.csv) saved 14,848 arithmetic bytes. Their combination saved 18,160. The overlap is 34 field elements or 544 bytes.

The resulting packet is 285,233 bytes, down from 303,349, because its one opening grew by 44 bytes. The pooled execution also introduces an extra pass over 968,884,224 range words, changes the order of challenges and retains more state at the barrier. The timing sample overlapped other local work. Use this result for byte accounting. The propagation hypotheses of I0206 must be checked again before applying its path bound across the shared suffix.
