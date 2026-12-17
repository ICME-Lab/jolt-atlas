---
id: O0256
from: [I0392, I0399, I0417, I0446, I0482, I0483, I0512, I0514, I0537, I0554, F3734, F3735, F3736, F3737, F3738, F3739, F3740, F3741, O0196, O0225, O0246, O0247, E03890, E03891, E03892, E03893, E03897, E03898, E03899, E03900, E03901, E03902]
keywords: [Gated DeltaNet, rational scale, prime divisor, effective gate, dense direction, weak write, signed code, synthetic trajectory, normalization, live innovation energy]
---

# The most accurate scalar gate lost on dense inputs

Use the [earlier 128-channel synthetic heads](O0246-feedback-cover.md), with four clocks, eight patterns, 4096 positions and gains one and 16. Repeat the 104 applicable historical trajectories and add 384 under the [integer-scaled rule](../intents/I0554-prime-clock.md). Every control digest matched. For each new policy both biased remainders reconstructed from their two low and two upper digits at all 33554432 sites.

With 256 first slots the shortest radius has maximum relative error 0.003155% in nominal gate strength. Maximum radius gives 0.126686%, searching the top tenth of radii gives 0.018600% and fixing one prime gives 0.272552%. With 512 first slots the shortest radius gives 0.006311% and the top tenth 0.051089%. Both top tenth searches selected multiplier one for every gate. Their benefit here comes from changing the key resolution and divisor together. The small-radius policies use multipliers through 126 and 63 respectively.

## Query RMS at gain 16

Compare in the original input units against continuous keys and values with the same clock and expiration, pooling all four clocks. The two repeated inputs have gate 1/256 and the same reference RMS of 0.47903.

| Policy | Dense independent | Dense aligned | Low gates, dense | Repeated axis | Repeated dense |
|---|---:|---:|---:|---:|---:|
| Old 25exact | 33.6833 | 28.6172 | 43.7446 | 0.01580 | 0.47903 |
| Old finest | 31.6791 | 27.3271 | 10.5305 | 0.23336 | 0.23336 |
| Short | 281.633 | 211.551 | 112.646 | 0.01615 | 0.47903 |
| Maximum | 33.8906 | 28.5966 | 12.1636 | 0.15920 | 0.17408 |
| Joint | 34.9439 | 28.9985 | 12.4236 | 0.15920 | 0.17408 |
| Fixed | 176.248 | 130.795 | 39.4940 | 0.11507 | 0.14464 |
| Wide short | 144.841 | 106.855 | 63.0068 | 0.02939 | 0.47803 |
| Wide joint | 29.0295 | 25.7815 | 9.0794 | 0.21862 | 0.21862 |

Wide joint improves the first three pooled errors over the old finest arm. On the repeated axis it costs over thirteen times the short arm's error. The best result on repeated dense inputs comes from the fixed prime, which performs poorly on the first three. A direction-sensitive rule would need to depend on authenticated current data. Taking the best result per trajectory after the fact would not supply such a rule.

## Could the raw read enter the output norm directly?

At all 1572864 new rows estimate the lower divisor from the exact raw squared length and stabilizer at target squared radius 128·2048². A preliminary norm allowance of (2³²−7) times this lower divisor misses 448638 rows using one global magnitude cap. With the triangle bound from individual integer innovation lengths only 64 are left, all in mid varied or jump independent. These lengths and the actual raw divisors were available to the experiment. A proof still has to certify any side information. In the wide joint arm, using the raw output lowered the error between continuously normalized vectors on 48 of 64 trajectories with nine ties. This diagnostic omits the integer rounding of that final normalization.

The [wide branch](../../bench/akita-opening-chain/research/prime-clock/README.md) extends the narrow analytical limits. Check its extra room conditions independently. No trained model, token-generation quality, actual Akita packet or timing enters this comparison. See the [policies](../../bench/akita-opening-chain/results/prime-clock/policy.csv), [trajectory results](../../bench/akita-opening-chain/results/prime-clock/cases.csv) and [summaries](../../bench/akita-opening-chain/results/prime-clock/summary.csv).
