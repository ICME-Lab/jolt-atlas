---
id: O0037
from: [I0143, I0150, I0160, I0170, O0024, O0034, O0036]
keywords: [verification, setup matrix, linear forms, physical footprint, memory lifetime, attention projection]
---

# A large verifier footprint precedes the attention range checks

[The eight verifier logs](../../bench/akita-opening-chain/results/verification-prefix/baseline.csv) from [the residual normalization comparison](O0036-reciprocals.md) record physical bytes on one M3 Pro, with four threads and the host verifier. The [extractor](../../bench/akita-opening-chain/research/causal/verify_samples.py) keeps the first sample at each named boundary. The operating system peak also includes allocations that came and went between samples.

On p1001 the first attention projection already used 469,125,184 B. At the end of the model reduction this was 467,011,840 B. After range checks it was 565,414,656 B. With the per-layer linear forms it reached 623,364,928 B. The next sample in the state tree was 364,497,792 B. On p54 the same first and form samples were 194,725,504 and 234,604,352 B.

At that first sample the process holds several Akita setups. During the attention checks the verifier builds separable public coefficients and a rotary table for each layer. These are two different lifetimes to investigate. Neither a field-element count nor the sample differences isolate the cost of a single allocation.
