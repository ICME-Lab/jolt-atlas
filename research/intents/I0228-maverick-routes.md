---
id: I0228
from: [I0225, I0226, I0227, I0026, I0038, F1556, E01910, E01912]
keywords: [Maverick, routed MoE, working set, token position, expert union, integer inference, GGUF]
---

# How many expert weights can a real batch omit?

Measure the [same first 24 held-out requests](../../bench/akita-opening-chain/results/omega/unseen/targets.csv) as the full-scale Ω comparison at the same public weight files, integer policy and KL. The 1,024th input is followed by one predicted token. Include every earlier causal row. Use the actual integer router after clamping and first-maximum selection. Split attention at request boundaries. Normalization and the feed-forward block are position-local, so concatenate rows for those operations only.

For every expert layer l, let A(l,S) be the set of experts selected at least once in positions S. If each expert has an independently authenticated commitment and selection itself is checked, the routed coefficients used by S number

    3 d fe Σₗ |A(l,S)|.

This is an optimistic source count. Charge the other matrices in full. A commitment spanning inactive experts can still force a full opening. A claim about products of a matrix and zero inputs needs no individual evaluation only if the verifier enforces the inactivity and product rule. Moving a commitment boundary can increase the root count, proof size or setup beyond the gain. Record the actual route unions at prefixes of the batch and of the causal window. Never treat independent uniform draws as the routing distribution.

## Controls

Use [the integer model](https://github.com/anthropics/FlashProve/tree/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/integrations/vllm/integer_model/integer_model) on the [registered public model](https://github.com/anthropics/FlashProve/tree/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/examples/maverick). A range stream can compute one layer's integers at a time. Require all tensor dimensions, the digest of the whole canonical integer checksum file, both configuration hashes, all 24 input digests, every reference output ID and every runtime range check. Do not publish the weights or per-tensor checksum file. The public aggregate digest compares the exact integer model. It need not certify unconsumed GGUF bytes, the full proving protocol or any timing equivalence.
