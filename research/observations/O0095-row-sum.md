---
id: O0095
from: [I0247, I0238, O0094, F1625, F1626, F1627, F1628, F1629, E02042, E02043, E02046, E02047]
keywords: [Akita, H100, partial sumcheck, one pass, rotary embedding, time vector, checkpoint, Network Volume]
---

# A seven-round prefix removes one 48-layer replay

The [restarted H100](../../bench/akita-opening-chain/results/row-sum/h100/machine.json) had the same configuration as [O0094](O0094-shift-opening.md). Its original Pod stopped and restarted against the same stored source and registration. Each run handled the same first 24 held-out requests with 1,024 positions. In both, 59,265,515,520 pre-shift sites contribute to the virtual low terminal. All 72 initial field elements and all 168 pairs of first-seven-round samples matched exactly. The protocol domains diverged immediately afterwards.

At the new low row point, the ordinary time factor is α times the original equality weights. The rotated Q/K factor is a [1,024-entry vector](../../bench/akita-opening-chain/results/row-sum/h100/transition.json). Its entries 0–3 have a nonzero 2 × 2 minor, excluding representation by a single equality vector scaled by a constant. The [implementation](../../bench/akita-opening-chain/research/row-sum/README.md) retained 9,059,696,640 bytes of signed clamped inputs to 36 rotary layers alongside 20,937,965,568 bytes of input projections. It took 0.037 s to scale the direct projections and fill the missing entries once the vector was known.

| [Same-Pod comparison](../../bench/akita-opening-chain/results/row-sum/compare.csv) | Two passes | One pass |
|---|---:|---:|
| Volume read included in source preparation, s | 39.084 | 37.512 |
| Source preparation, s | 42.820 | 41.494 |
| Registration check, s | 6.988 | 7.371 |
| Inference and capture, s | 126.680 | 59.218 |
| Row reduction including controls, s | 0.341 | 0.419 |
| Column reduction and opening, s | 28.129 | 23.567 |
| Start of first inference through proof receipt, s | 155.326 | 83.310 |
| Worker including startup and checks, s | 230.110 | 158.041 |
| Compressed host reads during online phases, GB | 927.315 | 695.195 |
| Maximum allocated on GPU, GB | 66.994 | 73.826 |
| Maximum reserved on GPU, GB | 71.158 | 80.346 |
| Highest cgroup counter, GB | 245.680 | 245.818 |
| Larger client packet, bytes | 92,222 | 90,173 |
| Smaller client packet, bytes | 90,974 | 89,245 |

These are individual measurements. The 46.36% reduction in the online interval includes a 4.56 s change in the model opening and changes in host transfer times. The removed replay accounts for exactly 232,119,595,520 fewer host bytes. The [volume measurement](../../bench/akita-opening-chain/results/row-sum/h100/volume.json) reached 6.188 GB/s for the complete source, with all hashes complete at 38.713 s. Server caches were uncontrolled. Stopping released the GPU, so the same Pod ID does not establish the same physical GPU.

The [independent verification](../../bench/akita-opening-chain/results/row-sum/h100-verify.log) matched the model pin, 24 predictions, expert digest, all terminal statements and 432 parser rejections. Isolated clients 0 and 23 checked one 78,697-byte Akita proof and six negative controls each. The [Lean argument](../Akita/RowSum.lean) and [axioms](../../bench/akita-opening-chain/results/row-sum/axioms.log) cover the public contraction and a conditional interactive error numerator of 184. The original 880 trusted bytes per request remain. This run does not prove lookup membership, the local nonlinear computations or the final prediction. The first coefficients are diagnostic draws preceding the trace. No complete inference speedup or full transcript security claim follows.
