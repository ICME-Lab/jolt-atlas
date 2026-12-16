---
id: O0214
from: [I0001, I0216, I0432, I0443, I0451, I0464, I0465, I0466, F3180, F3181, F3184, F3185, F3187, O0173, O0175, O0184, E03303, E03306, E03307, E03310, E03574]
keywords: [Akita, LogUp, two poles, quartet transfer, virtual SwiGLU, public proof, paired timing, FFN, Qwen3-0.6B]
---

# Merging at four leaves saved about two percent of the public FFN time

Prove the same [virtual v16 FFN](O0173-swiglu-proof.md) on the 28 layers and 64 complete supplied sequences, covering 22956 real input positions and 17375 response targets. Use the [implicit padding](O0175-constant-suffix.md), the same public layer inputs and outputs, and the same two original independent rational evaluations in each case. The literal control is the earlier binary. The shared control evaluates short base polynomials once per pair and reproduces the literal bytes. The [quartet transfer](../intents/I0465-pole-transfer.md) commits the two projected values and high coefficients for each sibling before a fresh evaluation. Only the proof changes.

All [192 real trials](../../bench/akita-opening-chain/results/quartet-proof/time.csv) verified in separate reader processes. Both original commitments, the range transcript and all side files agreed within every triplet. The [137-position signed fixture](../../bench/akita-opening-chain/results/quartet-proof/check.csv) is separate from timing. Its reader rejected [each of 19 changes](../../bench/akita-opening-chain/results/quartet-proof/tamper.csv), including all 16 transferred words. The [isolated tests](../../bench/akita-opening-chain/results/quartet-proof/tests.log) include direct values and implicit padding. These checks do not prove complete security.

## Means on the same trajectories

Use four Rayon workers on the shared local M3 Pro, one method at a time, with the long generation job finished. Rotate all six orders by request. [Warm production](../../bench/akita-opening-chain/research/quartet-proof/README.md) includes witness preparation. Wall includes process startup and input handling. The RSS row reports mean of per-process peaks in decimal GB. [Intervals](../../bench/akita-opening-chain/results/quartet-proof/effects.csv) use 30000 paired resamples of requests for ratios of means.

| Metric | Literal | Shared | Quartet | Quartet / shared [95%] |
|---|---:|---:|---:|---|
| Occurrence tree, s | 1.24215 | 1.24163 | 1.17903 | 0.94958 [0.94451, 0.95404] |
| Warm producer, s | 2.88041 | 2.88063 | 2.82113 | 0.97935 [0.97512, 0.98349] |
| Producer wall, s | 3.63670 | 3.63772 | 3.57730 | 0.98339 [0.98001, 0.98671] |
| Warm reader, s | 0.92375 | 0.92378 | 0.92591 | 1.00231 [0.99967, 1.00677] |
| Peak RSS, GB | 1.60804 | 1.62358 | 1.61716 | 0.99605 [0.99098, 1.00105] |
| Packet bytes | 854191 | 854191 | 864921 | 1.01256 [1.01241, 1.01271] |
| Packet plus side, bytes | 1163552 | 1163552 | 1174282 | — |

Relative to shared, all 64 tree times and 57 warm times fell. With quartet earlier in the pair the mean warm ratio is 0.98171 [0.97619, 0.98731] on 32 requests. With quartet later it is 0.97689 [0.97084, 0.98301] on the other 32. Against literal the whole warm ratio is 0.97942 [0.97533, 0.98353], versus 1.00008 [0.99575, 1.00455] for shared against literal. Sharing the integer arithmetic alone shows little time difference.

The [distributions](../../bench/akita-opening-chain/results/quartet-proof/distribution.csv) give warm standard deviations of 0.63831, 0.63608 and 0.63316 s and maximum producer peaks of 2.096, 2.127 and 2.158 GB respectively. Every quartet reduction costs 84·8·16=10752 extra bytes. Differences in opening length give an average total increase of 10729.6875 bytes. The experiment offers a measured tradeoff for this public stage. Host load, authenticated connections between stages and the end-to-end prover can alter its value. No task score, model-wide speedup or H100 result is inferred.
