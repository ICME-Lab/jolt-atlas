---
id: I0612
from: [I0554, I0555, I0557, I0608, I0609, F3743, F3745, F4111, F4112, F4116, F4117, F4118, O0259, O0314, E04342, E04343, E04344, E04345]
keywords: [Qwen3.5-0.8B, Qwen4-35B-A3B, Gated DeltaNet, query, energy budget, radius, gain, ablation, fixed point, joint remainder]
---

# Can query precision spend the slack left by clock and gain?

For the [fixed sequential drives](I0609-direct-query.md) keep the same update and clock. Choose a radius R in advance from the gain g, mantissa s and public bound c on the square root of the supported prefix. Take the integer Q in that ball. The interpreted direction Q/R probes 128P/(65536s). The raw integer read is still QᵀP, now in scale 512sR. Use that scale in the stabilizer as well. Increasing R does not change the gate policy or the state update for these drives.

Bound the virtual numerator, certify the direction and determine whether every residual pair fits the same table even at a larger R. Keep three distinct expenses visible. An authenticated rule for generating Q is still needed. A row-dependent scale must be bound for the stabilizer. A repeated query crossing different clocks may require a common smaller R. For causal generation c must be fixed ahead of the request or use a prescribed position schedule. An arbitrary change of c across a cache boundary could change the model.

Compare four constant radii and separate the discrepancy in the key, gate, query, integer update and normalized read by changing one operation at a time. The sizes of these differences cannot be added in quadrature without bounds on their correlations. Which change has the greatest leverage before a trained decoder is introduced?
