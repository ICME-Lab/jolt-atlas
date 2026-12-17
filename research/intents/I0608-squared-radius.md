---
id: I0608
from: [I0001, I0266, I0392, I0432, I0485, I0521, I0522, I0523, I0577, I0584, I0601, F3039, F3498, F3500, F3502, F3504, F3506, F3511, F3513, F3514, F4016, F4018, F4019, F4021, O0306, E04293, E04295, E04297, E04298]
keywords: [Qwen3-4B-Instruct-2507, Qwen3.5-0.8B, RMSNorm, squared radius, centered carry, fixed point, sparse directory, rounding]
---

# Can a nonsquare model width keep the same normalized precision and short trace?

Use the [4B text decoder](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/raw/cdbee75f17c01a7cc42f958dc650907174af0554/config.json) as the first transfer from the [registered 0.6B rule](I0601-registered-row.md). A row has n = 2560 coordinates. A nominal Q10 normalized row wants squared radius n·1024². The radius itself need never be represented. With positive stabilizer energy E, take the least permitted divisor d whose nearest integer direction h satisfies

    2d ⟨x,h⟩ − d²(‖h‖² + n k²) + E ≤ 0.

Here k is the desired normalized scale. Keep the half-up rounding convention and the previous overlapping digit ladder. At the preceding divisor any vector proving strict positivity suffices. Revisit candidate count, direction precision, signed storage, modular moment lifts and predecessor changes without an ambient power-of-two width.

## Spend bits only at the exceptional coordinates

At k = 1024 a coordinate can exceed signed 16 bits. Try a signed word everywhere plus an authenticated list of addresses and signed carries. The list must be fixed before any challenge that uses the row. Include the reconstructed integer direction in every read, moment, sparse predecessor difference, use by a matrix and policy evaluation. This changes disclosure. Treat an outlier-free gain adjustment as a separate integer function to be compared on complete requests.

Compare with the [0.8B text decoder](https://huggingface.co/Qwen/Qwen3.5-0.8B/raw/2fc06364715b967f1860aea9cf38778875588b17/config.json) of width 1024. The same calculation might also cover the 128 output values in one of its recurrent heads. Changing normalized scales changes the following projection, even before considering how its checkpoint gains are folded. No assumption on observed activation histograms should be needed for a deterministic storage bound.
