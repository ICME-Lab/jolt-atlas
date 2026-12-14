---
id: O0014
from: [I0150, O0008, O0013]
keywords: [Qwen3-0.6B, shared attention, QKV, public intermediates, squared norms, range product, communication, verifier cost, prover memory]
---

# Omitting public QKV traded a much smaller packet for more proving work

The [shared attention experiment](../intents/I0150-shared-attention.md) used the Q10 model, first WikiText-2 validation window, 1,024 inputs and a single prediction. The request, registration and original digit commitment agree with the residual-only comparison. Both verifiers used separate processes without the model matrices. These are individual process runs on an M3 Pro with four Rayon threads and Metal for parts of the prover. The attention, range and fraction proofs use CPU code.

| Measurement | Residual group | Also proving attention |
|---|---:|---:|
| Per-request bytes with public values | 242,460,950 | 18,210,358 |
| Verification seconds | 2.24 | 0.53 |
| Verification peak bytes | 574,720,640 | 576,817,792 |
| Proving seconds | 32.49 | 98.85 |
| Proving peak bytes | 4,305,858,496 | 8,977,209,472 |

The new packet sends 11,086,804 bytes of attention side information. Of those 5,505,024 bytes are 688,128 squared norms of Q and K rows. They are used to recover an integer normalization multiplier. The scalar product trees and coefficient setup took 19.92 s, the weighted fraction phase 14.64 s and the final read reduction 11.43 s. These phases still process all layers. Eliminating communication does not eliminate the calculations.

See [the paired residual measurements](../../bench/akita-opening-chain/results/normal/compare.csv), [the new measurements](../../bench/akita-opening-chain/results/causal/compare.csv) and [reproduction instructions](../../bench/akita-opening-chain/research/causal/README.md). Runtime observations do not estimate performance on CUDA, and the Q10 model differs from the FlashProve reference.
