---
id: I0008
from: [I0005, I0006, I0007]
keywords: [LLM proving cost, batching, table scans, recomputation, data transfer]
---

# How much can we reduce the total computation needed to prove LLM inference?

Proposal 27. Separate work per model, per batch, and per request. Account for full table scans, recomputation, transfers, proving, and verification to see where the dominant cost shifts.
