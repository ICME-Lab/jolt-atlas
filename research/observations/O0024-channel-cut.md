---
id: O0024
from: [I0160, F0792, F0793, F0795, F0799, F0800, O0023]
keywords: [causal attention, channel projection, rotary embedding, time reduction, phase peak, physical footprint, prover time]
---

# The read reduction shrank before the overall memory peak moved

The channel-first split uses [one public rotary array per layer](../intents/I0160-channel-cut.md). The observed coefficient count in each request was 8,064 separable terms across the 28 layers. The [16-file test](../../bench/akita-opening-chain/research/causal/repeat.py) compares public files with the [previous prover](O0023-quotient-reads.md), including the entire transcript and all openings. Each fresh process used the same Q10 checkpoints on a local M3 Pro with four Rayon workers and partial Metal acceleration. Read clocks cover both new projections, the return to individual rows and all other contributions to the last sumcheck.

For p54, p54-jp and p216 the whole read fell from 421, 444 and 1,749 ms to 139, 140 and 543 ms respectively. In all three the last increase of the process peak occurred between the preparation of the model claims and the completion of the first Akita opening. The residual and attention checks run afterward. Both sets of committed words already have to be available when the peak is reached.

See [the comparison](../../bench/akita-opening-chain/results/channel-cut/reads.csv) and [the footprint boundaries](../../bench/akita-opening-chain/results/channel-cut/footprint.csv). The first quantity is a local wall time, the second is a process measure on unified memory. One sample per case cannot give a distribution or attribute all memory changes to a specific array.

At T=1,024 the new projected vectors use 75,235,328 logical bytes. The restored time rows have 44,040,192 bytes. The old first stored fold for these planes had 704,643,072 bytes. The new schedule pays for 2,994,733,056 signed coordinate products per request. These counts do not include the 24 raw Q and K planes or the separate quotient projections.

On p1001 the inclusive read fell from 7.412 s to 2.288 s. Of the latter, 0.277 s went to projecting the time and head axes and 0.092 s to the return to individual rows. Total wall time went from 76.51 s to 68.00 s. Another process checked all 1,001 greedy decisions in 0.50 s. The packet still has 10,727,962 bytes. Its peak during proving was 7,379,060,480 bytes in the model reduction between weights.12 and gate.12. The wiki00 peak of 6,625,394,752 bytes was earlier, in the attention commitment. The same residual storage was already live in both intervals.

For the five T=1,024 cases the read times were 2.282–2.289 seconds compared with 7.073–7.518 seconds. The other three long cases, including the tied maximum and representative cover, reached their last increase during the first Akita opening. All eight final sampled peaks matched the process peaks. [I0161](../intents/I0161-state-words.md) targets the retained residual arrays.
