---
id: I0120
from: [I0001, I0103, I0104, I0111, I0113, I0114, I0116, I0118, I0119]
keywords: [Akita opening, Fold stages, quotient precomputation, range checks, host profiling]
---

# At what stage does Akita lose the ability to exploit LLM information?

In [I0118](I0118-small-grid.md) opening takes about 0.56 seconds. Even combined GPU intervals for digit and weight opening responses fall short of this time. We inspect what Akita reads at each stage to determine where it can exploit fixed weights, 3-bit digits and request-specific challenges.

Following [Akita’s Fold path](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/fold-path.md) and [official profiling](https://github.com/LayerZero-Labs/akita/tree/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-pcs/examples/profile), record intervals in the original implementation during actual standalone and two-request joint openings. Parent and child times overlap and should not be added. Likewise distinguish host stage times from GPU processing times. These measurements identify promising directions for further investigation. They cannot predict times for other models or GPUs.

## Observed intervals

The [record](../../bench/akita-opening-chain/results/qwen3-fold/opening.csv) covers one M3 Pro process proving Japanese then English and another proving both jointly. Each measurement is a single run in ms. These are active times from host-side `tracing`, including output rounding and logging overhead. In every case we checked the opening, reduction, commitments and required paths and verified independently.

|Interval|Japanese|English|Joint pair|
|---|---:|---:|---:|
|Entire Akita opening|568|543|724|
|Root relation preparation|161|137|187|
|Of which sampling and response generation|66.3|58.0|74.5|
|Of which next witness construction|64.2|64.9|74.6|
|Commitment to witness derived from root|31.1|30.7|38.6|
|Root stage 1, range checks|66.5|65.1|77.3|
|Root stage 2, binding relations and ranges|118|117|139|
|Of which quotient precomputation|65.3|65.3|73.6|

The root is followed by 6 nonterminal Folds and a terminal stage. The CSV includes the root and subsequent 6 Folds. Blanks indicate no separately observed interval of that name. The first Japanese proof and the joint proof starting a separate process also include transform table preparation. The joint case includes both the benefit of a single opening and first-use costs. Communication still requires delivering the joint opening to each party.

## What can these figures guide?

[Stage 1](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/sumcheck-stages.md) checks a new witness built by decomposing Fold outputs. Even small input weights or inference remainders do not imply equally narrow randomly weighted opening values or ring quotients. Conversely these checks cannot establish the original inference digit ranges.

Sparse response computation accelerated in I0112 and I0114 occupies part of the first sampling and response interval. Even eliminating that entire interval in the Japanese example would save at most 66.3/568, about 12% of opening time, with other work unchanged. We therefore prioritize the effect of [digit decomposition choices](I0121-opening-basis.md) on commitment and both checks, or how much duplicate work [joint openings](I0113-bundle.md) can remove across requests.
