---
id: O0008
from: [I0143, I0147, O0002, O0007]
keywords: [Qwen3-0.6B, residual proof, public intermediates, QKV projection, communication, verifier recomputation]
---

# Q, K and V accounted for most remaining communication after removing public residuals

We compared 7 pairs of runs on Qwen3-0.6B Q10 with the same executable on the same Mac, using the original inputs and a version that includes residuals in the proof. In every pair, the digit commitments and retained public values matched byte for byte. An independent verifier accepted both methods.

On the first WikiText-2 validation window with P=1,024 and R=1, communication including the extra opening fell from 357,236,597 to 242,460,950 bytes. Public values took 239,524,316 bytes, comprising 2,097,152 bytes of embeddings, 4 bytes for the winner's score and 237,427,160 bytes for Q, K and V immediately after projection. Q and K here precede normalization and rotation.

Both verifiers recomputed attention. In one cold run each, verification took 2.96 and 2.24 seconds and proving took 23.36 and 32.49 seconds respectively. These results alone cannot predict CUDA speed or the cost of moving Q, K and V into the proof.

See [stage timings and communication](../../bench/akita-opening-chain/results/normal/compare.csv), [bytes per projection](../../bench/akita-opening-chain/results/attention/public.csv) and [measurement procedure](../../bench/akita-opening-chain/research/normal/README.md).
