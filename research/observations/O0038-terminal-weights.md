---
id: O0038
from: [I0170, I0173, I0174, F0968, F0971, F0973, F0974, F0975, O0037]
keywords: [verifier memory, setup matrix, physical footprint, terminal projection, rotary embedding, delayed evaluation, Qwen3-0.6B]
---

# Setup lifetime and terminal coefficients affect different parts of verification

In [64 fresh verifier processes](../../bench/akita-opening-chain/results/verification-prefix/verification.csv) on one M3 Pro, eight control processes checked every element of the public setup against the stock schedule-specific setup and every terminal coefficient against the folded calculation. All inputs were [I0170 proofs](O0036-reciprocals.md). The [driver](../../bench/akita-opening-chain/research/causal/verification.py) used four worker threads with host attention. On wiki00 and p1001 it rotated all four configurations in four blocks after the control. Each other request had one timed block.

For p1001 the medians over four blocks were

| Material | Public coefficients | Peak bytes | Seconds | Range check ms | Final read ms |
| --- | --- | ---: | ---: | ---: | ---: |
| All at entry | Folded | 607,472,192 | 0.445 | 74.20 | 57.41 |
| Per opening | Folded | 301,402,528 | 0.435 | 75.60 | 55.41 |
| All at entry | At terminal | 596,658,496 | 0.365 | 25.67 | 30.85 |
| Per opening | At terminal | 283,716,096 | 0.360 | 25.26 | 31.21 |

For wiki00 the first and last combinations used 606,407,232 and 257,411,296 B in 0.400 and 0.315 s. All three direct prefixes on p1001 used their entire capacity of 6,082,560, 29,016,064 and 5,519,360 base elements respectively. The changes to setup lifetime were sufficient to reduce peak footprint. The second optimization shared 10,528 factor reads across 1,596 time and 644 channel vectors counted within layers and eight rotation evaluations across layers.

This comparison holds packets fixed. Process peak and boundary samples reflect allocator behavior. Four local trials with a wall clock rounded to 0.01 s are insufficient to resolve small speed differences. Combining the openings changes the largest setup, so its peak requires a new measurement.
