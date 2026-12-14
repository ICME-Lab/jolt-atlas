---
id: O0013
from: [I0148, O0008, O0012]
keywords: [Qwen3-0.6B, QWEN3S13, independent verification, native Shout, selector inventory, QKV, compact nonlinear]
---

# The archived Q10 layer can already check attention without publishing Q, K and V

We used the [existing layer driver](../../bench/akita-opening-chain/src/bin/qwen3-layer.rs) on the same p54 and p216 token lists as I0147, omitting the last predicted token from the model input. We kept full causal attention, Q14 normalization, Q4 rotary coefficients, the 20-bit exponent shift and the original Q10 MLP. We ran an unmodified driver built with [the historical Akita patch](../../bench/akita-opening-chain/akita-opening-chain.patch) and saved the public statement and proof. A separate process read only these two files. It accepted the two layer-zero proofs and rejected one change in the reduction and one in the opening for each.

| Positions | Statement B | Proof B | Native selector rows |
|---:|---:|---:|---:|
| 54 | 110,073 | 162,849 | 15,327,324 |
| 216 | 277,619 | 199,523 | 64,115,520 |
| 1,024 | Size only | Size only | 374,392,848 |

The statement includes the trusted layout, input, model and output commitments. These proofs alone do not bind those endpoints to a token request or prove the language model's final outputs. At 1,024 positions we counted 12 selector shards with 29 variables in the default layout. Row counts are neither proof bytes nor a memory lower bound. The earlier [128-position tests](../../bench/runs/qwen3-compact-nonlinear-cpu-smoke.csv) used a different input.

[Replay data](../../bench/akita-opening-chain/results/qa-review/layers.csv) and [verification instructions](../../bench/akita-opening-chain/results/qa-review/README.md).

## All-layer trace cross-check

The same driver in trace mode read the checkpoint and processed all 28 layers. For each case we compared Q and K after normalization and rotation, V and rounded o against the current verifier running the original full panel proof. All 224 byte comparisons matched, covering 9,289,728 and 37,158,912 signed integers respectively. [Per-view digests](../../bench/akita-opening-chain/results/qa-review/views.csv) preserve the exact order. The trace test makes the archived driver a useful independent oracle for those cases. It does not turn the two layer proofs into request proofs.
