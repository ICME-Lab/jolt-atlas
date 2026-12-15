---
id: O0073
from: [I0207, I0215, I0219, I0222, F1493, F1520, F1521, F1524, F1526, F1527, F1528, F1529, O0070, O0071, O0072]
keywords: [Fiat-Shamir, continuous squeeze, fixed error, conditional query budget, nonce placement, Akita]
---

# Charging contiguous responses changes the target-124 estimate

For the paired target-124 packet, [pricing](../../bench/akita-opening-chain/results/challenge-runs/rates.csv) each of 4,898 calls separately gives a conditional 100-bit ceiling of 20,648,071 extra queries. Counting 4,778 recorded responses gives 3,441,345 with additive losses. The [fixed-error bounds](../Akita/ChallengeRuns.lean) raise this to 16,776,564, still 652 below 2²⁴. The [first two calls](../../bench/akita-opening-chain/results/challenge-runs/nontrivial.csv) together cost 16 units before the codec allowance. The direct packet gives 16,776,596 under the same refinement.

Hypothetically moving the work before each maximal response gives 17,317,744 at six expected application trials under the refined model, or 17,895,002 at 22 trials with additive losses for the paired case. Both prospective schedules change the transcript. The calculations assume ideal responses, true substitutions and independent additive offsets for the refined runs. F1529 shows why reusing a coordinate can invalidate the refinement. The estimates include the PCS and codec allowances and leave extraction and concrete sponge security open.

To recompute from the archived reader events, run `python3 -B research/challenge-runs/runs.py results results/challenge-runs` under `bench/akita-opening-chain`.
