---
id: O0166
from: [I0432, I0433, I0434, O0161, O0163, E03024, E03074, E03076]
keywords: [Qwen3-0.6B, attention, paired poles, public advice, native Akita, direct gaps, prover time, visibility mask, generation]
---

# Fewer visible pairs save 3.91 seconds in an attention proof while changing task quality

Use [one public stage](../intents/I0434-sink-proof.md) on the two [1024-position trajectories](O0163-sink-quality.md) of g26 for WikiText test offset 100000. A 128-group mask limits each selected physical head to the initial 32 and latest 96 positions. The other 96 groups see the entire prefix. This changes the computation and hence the downstream inputs. Both producers reconstruct the rounded outputs at all 28 layers. Both readers check the proof including the late Akita opening. The [reproduction procedure](../../bench/akita-opening-chain/research/sink-proof/README.md) uses an Apple M3 Pro CPU, four Rayon workers and four alternating pairs. The local system is shared.

## Fixed length

Medians in seconds from the [component table](../../bench/akita-opening-chain/results/sink-proof/summary.csv) are over runs, so component medians need not sum to the median total.

| Work or size | Full | Shorten 128 groups |
|---|---:|---:|
| Live pairs | 235110400 | 132235264 |
| Slots | 235143168 | 134217728 |
| Blocks | 113 | 64 |
| Prepare | 1.452 | 0.854 |
| Projection | 0.320 | 0.319 |
| Histogram | 0.255 | 0.148 |
| Commit | 0.006 | 0.006 |
| Tree | 7.466 | 4.242 |
| Table | 0.081 | 0.081 |
| Open | 0.336 | 0.336 |
| Warm producer | 9.899 | 5.987 |
| With input read and binding | 10.544 | 6.632 |
| Producer process wall | 11.080 | 7.084 |
| Warm verifier | 0.767 | 0.748 |
| Verifier process wall | 1.456 | 1.437 |
| Producer peak RSS, GB | 2.128 | 1.723 |
| Reader peak RSS, GB | 0.976 | 0.975 |
| Packet bytes | 1019966 | 608819 |
| Packet plus side bytes | 238653502 | 238242355 |

Warm producer means and sample standard deviations were 9.924 ± 0.114 vs 5.992 ± 0.019 s. The paired ratios range from 1.643 to 1.681. Warm verifier ratios range from 0.985 to 1.037. Each transcript discloses 237633536 bytes on top of the framed reductions, commitment and PCS proof. The public input adds 529006816 bytes to either total. Shrinking the packet changes transmitted bytes by just 0.17% with advice included. The last full proof failed all [18 negative checks](../../bench/akita-opening-chain/results/sink-proof/tamper.csv) as intended when supplied with changed data. Four proofs per treatment reproduce the corresponding packet and side hashes.

## Precision constraint

In the separate [256-answer pilot](O0163-sink-quality.md) the smaller proof's integer rule scored 137 vs 159 BF16. Its observed drop exceeds all three illustrative tolerances in [I0432](../intents/I0432-quality-time.md). The paired interval overlaps the five-point boundary. Full g26 scored 158 and cleared the pilot's five-point screen. These data alone give no measured gain among the qualifying options. Combining these fixed-length stage times with the pilot's variable lengths would not measure seconds per correct answer. The remaining operators, disclosure reduction and actual answer lengths all matter.
