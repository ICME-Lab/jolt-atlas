---
id: I0084
from: [I0006, I0007, I0014, I0031, I0032, I0080, I0082, I0083]
keywords: [causal verification, greedy decoding, KV cache, batched openings, trace generation, teacher forcing]
---

# Can we verify an already generated response in one causal batch?

Fix a known sequence with prompt length P≥1 and response length R≥1. Using zero-based indices, compare outputs at t=P−1,...,P+R−2 with the IDs at t+1. The inputs require T=P+R−1 rows. Bind the final response token as a label. It is also needed as input only if a further output is requested.

[Lean](../Akita/Causal.lean) shows that if position i in each layer is a function of positions 0..i in the preceding layer, replacing everything after the current position preserves the prediction at any depth. Separately check that the sequential implementation’s cache agrees with this function. Differences in KV rounding, absolute positions, masks, windows or tie-breaking invalidate the correspondence. Randomized decoding requires binding the sampling rule and randomness. We test fixed-length greedy generation here.

With full attention, layers 1–27 require all T rows. Layer 28 needs all rows for K,V and only R rows for Q,O,MLP. The experiment also uses all rows at layer 28 for comparison. The vocabulary needs only R rows. Naively rerunning earlier layers processes RP+R(R−1)/2 rows. A sequential KV cache already brings the row count to T. Batching the proof saves work by sharing row-independent weight processing and openings.

Rounding digits and differences determined during trace generation can go straight into tables. Contract only after binding every value that must be fixed before seeing the challenges. Even if generation and commitment are pipelined, reads depending on future challenges require retained data or a way to recompute it.
