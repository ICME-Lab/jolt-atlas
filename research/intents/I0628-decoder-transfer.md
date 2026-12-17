---
id: I0628
from: [I0001, I0406, I0432, I0624, I0625, O0138, O0332, O0333, E04469, E04482]
keywords: [Qwen3.5-0.8B, teacher forcing, channel calibration, recurrent layer, propagation, vocabulary, cross entropy, first layer]
---

# Do smaller recurrent errors reach the last prediction?

The [first trained block](../observations/O0333-column-plan.md) shows a large difference between static choices at a fixed value cap. That discrepancy has units of a hidden residual. An output near a tie may change its decision after a small perturbation, and a larger error can lie mainly in a direction the rest of the network discards.

## Isolate the intervention

For the same eight held histories reproduce the integer directions at layer zero. Keep every choice fixed before reading the new endpoint numbers. Replace only the part after the input projections, convolution and gates covered by the previous comparison. Apply the same learned output transform. Compare the unperturbed path with Q10/W9, the previous schedule, common 896, weighted 512 and the mixed assignment selected on the demo. Keep the other 23 layers and all feed-forward sublayers on the stored reference weights and continuous arithmetic.

Use all 1,023 known next tokens in each window. Compare the full distributions at those positions by KL(reference ‖ candidate), top-one agreement including a margin breakdown, and the difference of negative log probabilities of the same recorded targets. Track changes to the residual at intermediate depths. Independently compare the unmodified calculation with a checkpoint reader, including the numerical spread caused by precision and implementation. Calibrated and held windows have different roles. These texts are teacher-forced probes. Only a separate decoding study could measure changes to completed answers.

## Limits

Record the arithmetic precision of every intervention and the weights fetched. The claimed fixed-point theorem concerns only the bounded recurrent operation and its readout. The decoder used for propagation has no linked Akita proof. This measurement cannot price proving time or establish that an entire model using the same schedule retains its capabilities.
