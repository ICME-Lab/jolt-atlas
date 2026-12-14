---
id: I0130
from: [I0001, I0005, I0009, I0081, I0094, I0099, I0107, I0108, I0123, I0127, F0175, F0178, F0231, F0258, F0305, F0499]
keywords: [sumcheck soundness, shared challenges, multilinear extension, Fiat–Shamir, transcript accounting, Akita, security bits]
---

# How should we count the last 6 sumcheck coordinates when opening 1,001 predictions together?

The [original accounting](I0099-row-first.md) added the error for the 6 coordinates aggregating gate planes to the error for the 24-round sumcheck. Both use the same challenges. Which error remains becomes fixed upon receiving all plane claims after round 18. Fix the transcript through this point and allow arbitrary choices of subsequent responses.

We state the scope of proved conditions in light of [FlashProve’s theorem assumptions](https://github.com/anthropics/FlashProve/blob/main/lean/THEOREM.md), [Akita sampling and post-opening extraction](https://layerzero-labs.github.io/akita/how/transcript.html) and [special soundness from Attema et al.](https://link.springer.com/article/10.1007/s00145-025-09569-y). We consider the interactive integer inference reduction when tables can be fixed in advance. The initial binding in the verification file can fix public intermediates alone. Extracting all committed tables from the final opening requires separate conditions.

## Bound under explicit conditions

See [Lean F0534–F0542](../Akita/Suffix.lean). Let q be the quadratic extension field size (2⁶⁴−59)². Assume each draw is uniform and independent of preceding messages. Exactly one of the following cases is fixed just before sampling the last 6 challenges.

- At least 1 of the 114 tables has an error in at least 1 of its 64 plane claims. Fixing the first error, the difference of multilinear extensions for that table must vanish at the common point. Given correct openings, this has probability at most 6/q. All other 113 tables must pass simultaneously, so no factor of 114 is necessary.
- All planes are correct. The probability that an error surviving up to this point disappears is at most 6×9/q, provided each round’s difference is nonzero and has degree at most 9. Intermediate messages may adapt to the preceding draw.

Use the larger bound of 54/q for these two paths. Including the preceding 10 sumcheck rounds, the affine combination after fixing 84 down values and the next 8 sumcheck rounds gives (90+1+72+54)/q. Assuming another 32/q for the [initial condition related to F0258](I0099-row-first.md) gives 249/q. Following the [Akita specification](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/transcript.md), we conservatively counted distance per conversion as 2⁻¹⁶⁰.

    e = 249/q + 40/2^160
    e < 2^−120 < 2e
    10^6 e < 2^−100 < 2^21 e

These illustrate union bounds without an independence assumption. They do not mean two attempts break the protocol. The scope differs from the individual sampling budget in [I0107](I0107-attempts.md). Deriving the Guards in F0539 and F0540 and initial assumptions for arbitrary malicious provers and every implementation path remains open. In particular, this estimate excludes conditions for fixing all tables before opening, the Fiat–Shamir transform and Akita’s internal guarantees.

## Comparison with the actual transcript

The [independent verifier log](../../bench/akita-opening-chain/results/qwen3-fold/prefix-events.csv) reads the proof from [I0127](I0127-long-reply.md) and records events up to the first handoff to Akita opening. The initial 32 B are a public digest. The verifier read 38 messages from the proof containing 20+216+84+36+7,182+156=7,694 extension-field elements. At 16 B each these total 123,104 B. Challenge sampling uses 40 messages to obtain 10,696 extension-field elements from 171,824 B. Of these, 9,510 are coefficients obtained together. We distinguish coefficient count from the number of randomness conversions. Recording used Akita’s logging-transcript feature and was excluded from ordinary measurements.
