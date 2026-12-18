---
id: I0780
from: [I0559, I0602, I0778, I0779, F0186, F3770, F3772, F3773, F3774, F4033, F5837, E05502, E05508]
keywords: [token request, response boundary, causal inference, target positions, greedy, deterministic sampling, Q4Head38, Q4Pair38]
---

# Does verifying the complete fixed tape imply sequential generation?

The transcript includes the last response ID. The causal computation consumes only p+r−1 IDs. Its eligible prediction rows start at p−1 and end just before p+r−1. The live limit is 1024, so the public token sequence itself can contain 1025 IDs. Connect the [full vocabulary ranking](I0779-registered-screen.md) at each of these rows to a recurrence starting from just the prompt.

Use a fixed selection function of response offset and the ranked ID/score pairs. This preserves every detail of the actual sampling policy by requiring the exact same function, seed and key on both sides. Keep the independent meaning of an arbitrary comparison report. A strict match checks all targets in order and allows either of the designated stop IDs in the last position, or a non-stop ID at the limit. Neither stop is allowed at an earlier response position. A prompt may contain these IDs.

The lemma needs a common trajectory for all rows with the same registered embedding, operations and final normalization. It must allow any validated tape. Later results must supply the causal invariant, the readout evidence and the transcript binding. Check the single-lane implication before discussing the probability that both paired reports are wrong.
