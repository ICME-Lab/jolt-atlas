---
id: I0241
from: [I0001, I0009, I0179, I0236, I0239, F1591, F1592, F1600]
keywords: [first false transition, adaptive output, linked checkpoints, local soundness, stopping time, conditional error]
---

# Does choosing the final answer after the first block increase the interactive loss?

A verifier checks a single client. Consecutive blocks must share each state exactly, and every transition has a deterministic correct result. Require the outgoing state and a certificate of a fixed bad residual for an incorrect step before the draw for that step. The whole history, including peers, may affect subsequent blocks.

Instead of fixing a wrong final token before the first challenge, consider the event that any incorrect transition survives all checks up to and including that transition. Such a prefix exists whenever the accepted state yields a wrong token, even if the reported token was chosen only at the end. The earliest incorrect transition is determined before its own test. A bound on this prefix event could avoid both a factor for the vocabulary and a factor for the layers. A client chosen after observing the transcript is a separate issue.

Use the [trace continuation](I0239-trace-inputs.md) as a possible local certificate. Keep its arithmetic and authentic endpoint assumptions explicit. A wrong transition caused solely by an unchecked comparison, permutation or nonlinear equation need not have this certificate.

[F1601–F1604](../Akita/LinkedOutputs.lean) give the stronger prefix bound and allow an existential wrong output separately on every accepting tape. With a fixed client and the [local arithmetic conditions](I0239-trace-inputs.md), the numerator remains 196. The endpoint rule may be many-to-one. A designer must still show that an incorrect step cannot pass solely because a non-product constraint was left unchecked.
