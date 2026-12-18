---
id: O0397
from: [I0743, F5549, F5550, F5551, O0391, E05304]
keywords: [one pole, column totals, range, Q4Head36, H100, response boundary]
---

# One guarded word product saves about 40 ms on history

[Run 107](../../bench/akita-opening-chain/results/qwen3-4b/run107/warmed.csv) adds the [guarded range layer](../../bench/akita-opening-chain/research/qwen3-4b/priced.patch) to the dynamic byte products and signed opening path of [O0391](O0391-byte-project.md). The GPU generates the nonce, draws all field samples and serializes the packet with the new header. The public bit totals add 128 bytes. Each replay covers 1024 executed slots and 1001 greedy predictions on one H100 80GB HBM3.

| Profile | Whole ms | Range ms | Predictions/s | Bytes |
|---|---:|---:|---:|---:|
| Two poles | 1123.981 / 1123.634 | 204.416 / 204.443 | 890.6 / 890.9 | 265632 |
| Guarded single pole | 1083.562 / 1085.473 | 164.102 / 164.775 | 923.8 / 922.2 | 263704 |

Use the final three history requests per process after history and space. Repetitions use the same nonce 7695152. The extra width of the public header and several unrelated native opening lengths are included. The warm three-worker [reader](../../bench/akita-opening-chain/results/qwen3-4b/run107/reader-phases.csv) cost is 18.997 ms for history, excluding registration. Both paired schedules pass. See the [independent checks](../../bench/akita-opening-chain/results/qwen3-4b/run107/reader.log) and [native controls](../../bench/akita-opening-chain/results/qwen3-4b/run107/native.log).

This changes the disclosure and ideal work accounting of the word product. It does not change the integer predictions. The range ledger alone provides no end-to-end security level. The two-pole histogram remains active.
