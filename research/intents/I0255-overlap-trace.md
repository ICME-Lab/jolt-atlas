---
id: I0255
from: [I0254, I0237, O0099, E02084, E02086]
keywords: [Akita, Maverick, H100, pipeline, concurrent proof, response retry, working memory]
---

# Can the trace prover run during the next layer without changing the transcript?

On [three live layers](../../bench/akita-opening-chain/results/live-trace/three/verify.log) the three openings consumed 5.32 s out of 7.06 s for the added trace work. The local transcript ends with 194 values and the PCS statement. The next layer reads the preceding residual, updated local histories and its supplied weights. None of these depend on the previous opening bytes.

Use one CPU prover and one outstanding statement. After supplying the first signed response for layer i, allow the application to continue through the next inference, source encoding and both image transforms. Hold the preceding source unchanged in case Akita requests another response. Send the next commitment only after receiving the entire proof and satisfying any retries. Release that source before the next occurrence proof. Drain the final opening after the head reduces its inputs, before the registered model opening.

For two consecutive sources the additional live signed array is 6,509,559,808 bytes. Measure the actual peak, including the allocator and the full host model. Separate elapsed time in the overlap window from waiting after that window. A full pipe could delay proof delivery. A decline in one interval can coincide with a slower producer. Compare complete online time.

Keep [the serial experiment](I0254-packed-trace.md) as the control. Require the same application messages, commitments, PCS statements, projections, routed choices and outputs. Check all proofs independently even when the raw signatures coincide. Test response retries with an artificial dialogue since a real run can finish with just the initial callback. The question concerns scheduling a fixed protocol, leaving its remaining inference assumptions unchanged.
