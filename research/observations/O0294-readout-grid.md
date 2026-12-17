---
id: O0294
from: [I0591, O0293, F3951, F3952, F3953, F3954, F3956, E04200, E04201]
keywords: [Qwen3-0.6B, exact vocabulary, adaptive comparison, row histogram, H100, sampled policy, CUDA Graphs]
---

# A one-byte per-target scale recovered the two high-entropy histories

One H100 80 GB on CUDA 13.2 ran the [device author](../../qwen3-proof/device/inference.cuh) against the unchanged once24 registration. It chose the leaders using every original logit. It then formed 256 histogram bins for each target. For raw gap g and radius R use floor(g / (8192·(65536+10R))) clamped to [0,255]. Take the smallest positive grid index whose inclusive tail has at most 256 entries, or 256 for a saturated tail. Increase that index as needed so that the raw vector norm is at most 1008 times the step. The step equals 8192 times the index.

Route 2 of Q3cuda01 includes the index minus one before any comparison challenge. The [reader](../../qwen3-proof/src/vocab.rs) accepts any such byte meeting the direction and residual guards. Neither the histogram nor its accuracy is an acceptance condition. The [integer bounds](../Akita/ReadoutGrid.lean) explain why the signed high byte fits and why a dense tie at the cutoff can still exhaust the 262144 exact edges. The projection is auxiliary and the authenticated raw scores determine rank.

| Sources / targets / kept | Fixed edges | Adaptive edges | Positive edits | Packet B | Replay ms |
|---|---:|---:|---:|---:|---:|
| 33 / 33 / 20 synthetic | 1,267,517 | 4,566 | 6,231 | 2,927,048 | 241.668 |
| 1024 / 1024 / 20 synthetic | 79,224,479 | 159,244 | 179,141 | 20,933,700 | 958.735 |
| 244 / 151 / 20 sample | 143,372 | 14,531 | 30,541 | 5,045,236 | 362.524 |
| 1024 / 1001 / 1 greedy | 21,320 | 4,217 | 205,139 | 18,566,477 | 942.375 |

The [CPU screen](../../bench/akita-opening-chain/research/qwen3-device/grid.py) used the public integer rule on the same inputs. Fixed counts include leaders at step 786432 and quantify required work even beyond the capacity of the fixed author. [All screened rows](../../bench/akita-opening-chain/results/qwen3-device/grid/screen.csv) include alternative steps and norm checks. Exact scores, both edit counts, peak per-target counts and hashes of the complete selected step lists agree with [device packets](../../bench/akita-opening-chain/results/qwen3-device/run56/projection.csv) on the four displayed histories. The adjusted width favors edge capacity. Omitting 10R on the greedy case reduced estimated edit bytes from 1,072,508 to 71,508. The fixed greedy packet was 779,029 bytes shorter.

[Wall times](../../bench/akita-opening-chain/results/qwen3-device/run56/replay.csv) are medians of two replays except for four on the large split greedy case. They include the upload and final mapped return. [Setup](../../bench/akita-opening-chain/results/qwen3-device/run56/setup.csv) is separate. Every duplicate was byte identical within this route. Signed one-word and split counters agreed on the greedy history. The reader verified [thirteen distinct packets](../../bench/akita-opening-chain/results/qwen3-device/run56/verified.csv), including all [eight synthetic histories](../../bench/akita-opening-chain/research/qwen3-device/shapes.py) with exactly the CPU reports. The synthetic histories were chosen independently of the model and had no matching generated response. The sample passed strict verification. The greedy history had 976 matches and failed strict checking at position 39 as before.

[Six malformed ID requests](../../bench/akita-opening-chain/results/qwen3-device/run56/rejected.csv) and the next valid one shared one graph. The [reader suite](../../bench/akita-opening-chain/results/qwen3-device/run56/reader.csv) includes a changed step, an altered layout and an invalid short projection. The older fixed-route suite still gave the original two accepts and 28 expected failures. These tests establish interoperability on the measured cases. They do not guarantee space for every possible history.
