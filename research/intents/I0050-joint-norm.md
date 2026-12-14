---
id: I0050
from: [I0014, I0037, I0040, I0044, I0045, I0048]
keywords: [Akita Fold, simultaneous shortness, shared nonce, random signs, rejection probability]
---

# How can we lower-bound the probability that multiple responses are short simultaneously?

In [Akita's nonterminal Fold](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/akita-fold.md), multiple groups share one nonce. Individual response success rates do not guarantee that all responses pass together. Dependence is especially relevant when corresponding blocks share randomness.

For [draws without operator norm rejection](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/transcript.md#decoding-one-challenge), sign bits remain uniform even conditional on positions. Fix the input digits before sampling and assign separate randomness to distinct blocks within each response. Can we express each coefficient as a weighted sum of independent signs and bound the probability that any coefficient reaches the limit? Distinguish worst-case shortness for extraction from the number of retries by an honest prover.

## A single trial

The [sign count](../Akita/Signs.lean) considers M coefficients using the same uniform sign sequence. If the sum of squared weights for each coefficient is at most V, the fraction of sequences for which any absolute value reaches L or more is at most 2 M exp(−L²/(2V)). We bound the mean of an exponential for each coefficient and then sum over all coefficients, so independence between coefficients is unnecessary.

Consider 64 coefficients, with 31 of absolute value 1 and 10 of absolute value 2. Divide each input digit by its absolute bound σ. For one output coefficient, a single block contributes at most 31 + 4 × 10 = 71 to the sum of squares. Negacyclic sign reversals leave this unchanged. For at most 342 blocks, we may use V = 24,282. If a response uses the same sign twice, first add the corresponding weights together.

If at most 2³⁰ actual coefficients are checked together and all absolute values below 1,152 σ are allowed, the per-trial rejection probability from this cause is at most 1/256. We also proved the numerical comparisons up to this point in Lean. The threshold and coefficient count are assumptions. Existing configurations may fail to satisfy both. Assess the input digit count, response decomposition and its allowed bound, failures of other checks, and extraction shortness separately.
