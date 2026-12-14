---
id: O0018
from: [I0152, I0153, I0154, F0739, O0015, O0016, O0017]
keywords: [FlashProve, equality round, tree cost, GKR, Qwen3-0.6B, proof communication, carried endpoints]
---

# Equality rounds saved the predicted number of fields on eight complete requests

The [paired comparison](../../bench/akita-opening-chain/results/weighted/trees.csv) checks [I0154](../intents/I0154-weighted-rounds.md) against [the original cubic messages](../intents/I0152-tree-endpoints.md). The public request, hints, digit commitments, residual table information and attention table information had identical hashes. All eight weighted proofs passed a separate verifier with the registered Qwen3-0.6B Q10 model. This includes two short inputs, a medium input, a tied attention maximum, two prediction counts, a long fixed prefix and a representative cover.

| Padded positions | Equality functional B | Carried endpoints B | Total tree savings B |
|---|---:|---:|---:|
| 64 | 451,280 | 51,600 | 502,880 |
| 256 | 595,344 | 59,728 | 655,072 |
| 1,024 | 770,416 | 68,688 | 839,104 |

The new transcript domains changed the opening lengths. The sum of the three opening savings ranged from −269 to 222 bytes. On p1001 the two reduction streams went from 2,750,912 to 1,911,808 bytes. The whole request changed from 14,400,467 to 13,561,618 bytes. Applying [the same byte shuffle and Zstd transport](O0015-interval-transport.md) to the unchanged three side files gives 7,452,751 bytes. The 2,101,156-byte hints file still contains 2,097,152 bytes of input embeddings even though the initial state is already committed.

See the [full measurements](../../bench/akita-opening-chain/results/weighted/compare.csv) and [replay instructions](../../bench/akita-opening-chain/research/causal/README.md#weighted-tree-rounds). Each case used a fresh M3 Pro process with four Rayon workers and partial Metal acceleration. The first five cases through p1001 ran before the next Lean build. Some later cases overlapped other local work. They test bytes and verification. The new domains and single runs preclude a precise estimate of speed improvement. This is an unmasked protocol.
