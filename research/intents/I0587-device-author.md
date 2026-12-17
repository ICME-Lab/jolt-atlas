---
id: I0587
from: [I0001, I0200, I0559, I0585, I0586, O0055, O0285, E04148]
keywords: [CUDA Graphs, GPU residency, Fiat-Shamir, device author, inference proof, H100, Akita, sumcheck, Qwen3-0.6B]
---

# What can one device prove between receiving IDs and emitting proof bytes?

Register the fixed model and prepare public shapes once. Between accepting a fresh token sequence and producing the complete proof, the host may submit work and transport the endpoints only. Bind the expected request, response and policy. Keep conditional logic, transcript updates, work searches, all reductions, commitments, openings, failure handling and wire assembly on device. A separate reader should need no GPU, raw checkpoint or private state. Account for setup, workspace, actual request and result sizes separately.

[The last scalar level](../observations/O0055-device-level.md) motivated a full transcript in the graph. The earlier CUDA model and the standalone Akita opening show where capture can begin. Identify their schedule, packing, work and transcript assumptions before adopting them. Use [the paired run](../observations/O0285-catalog-pair.md) as an integer and claim control. Reconsider the proof layout if preserving the host's order would impose avoidable traffic, synchronization or sequential work.

[O0286](../observations/O0286-signed-graph.md) clears the native opening step on a synthetic signed table. [F3909–F3913](../Akita/DeviceAuthor.lean) delimit what the extra projection checks. Given fixed tables, one fixed bad vector suffices for the bound of 10 divided by the field order, even with a shared high point. Independent high points offer a stronger bound when several vectors are wrong. Keep them separate for now. This accounts for neither the underlying openings nor the Fiat–Shamir transformation.

The same [file](../Akita/DeviceAuthor.lean) gives a sharp bound for arbitrary partial sums and a sufficient condition for disjoint reduction trees (F3914–F3915). F3916–F3917 specialize integer budgets to attention and the two FFN limbs. Check model-specific envelopes separately, including the added diagonal mass. Actual device rounding, operand conversion and the reduction scheme remain implementation obligations.

[DeviceBins](../Akita/DeviceBins.lean) arose while accumulating tags by exact readout ID and by lookup key. F3918–F3919 and F3926 justify fixed pairs of counters with a bounded fan-in. F3920–F3925 allow one word per coordinate without that cap. Each wrapped addition leaves an increment of 59 to perform. The potential equals the word plus the pending sum plus the modulus times the number pending, and decreases by exactly one modulus per atomic operation. The sharp bound of 2N−1 includes repeated overflow during a correction. Returning an old value may be costly under contention, so the choice still needs measurement.

[O0288](../observations/O0288-device-author.md) demonstrates this path on the full supplied history. Two independent H100 deployments agree on every packet. Keep byte equality as a control when revisiting the range and lookup bottlenecks. The current evidence leaves a separate registration trust boundary, fixed public shapes, explicit disclosures and a large resident workspace. Correctness of the CUDA implementation and a complete protocol security proof remain open.

[O0292](../observations/O0292-parallel-openings.md) finds the benefit of three event-ordered native openings on one prepared H100. [I0590](I0590-integer-trace.md) follows the remaining scratch peak. The [reader and build instructions](../../qwen3-proof/README.md) include a one-token strict example.
