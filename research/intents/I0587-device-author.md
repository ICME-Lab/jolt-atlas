---
id: I0587
from: [I0001, I0200, I0559, I0585, I0586, O0055, O0285, E04148]
keywords: [CUDA Graphs, GPU residency, Fiat-Shamir, device author, inference proof, H100, Akita, sumcheck, Qwen3-0.6B]
---

# What can one device prove between receiving IDs and emitting proof bytes?

Register the fixed model and prepare public shapes once. Between accepting a fresh token sequence and producing the complete proof, the host may submit work and transport the endpoints only. Bind the expected request, response and policy. Keep conditional logic, transcript updates, work searches, all reductions, commitments, openings, failure handling and wire assembly on device. A separate reader should need no GPU, raw checkpoint or private state. Account for setup, workspace, actual request and result sizes separately.

[The last scalar level](../observations/O0055-device-level.md) motivated a full transcript in the graph. The earlier CUDA model and the standalone Akita opening show where capture can begin. Identify their schedule, packing, work and transcript assumptions before adopting them. Use [the paired run](../observations/O0285-catalog-pair.md) as an integer and claim control. Reconsider the proof layout if preserving the host's order would impose avoidable traffic, synchronization or sequential work.
