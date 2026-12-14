---
id: I0083
from: [I0001, I0006, I0008, I0009, I0012, I0029, I0038, I0077, I0080, I0081, I0082]
keywords: [Akita registration, digit tables, inference trace, quantization, Fold]
---

# What remains if we start with Akita’s registered tables and the digit tables needed during inference?

Split the model matrices into equally shaped tiles. At registration, check ranges and padding, commit the tiles with Akita and fix the normalization coefficients and public tables alongside them. At inference time, select low digits already produced by quantization. If the next read needs only a weighted sum, put the high digits in the same table. Rounded values disclosed directly need no separate copy of their high digits.

Tracing dependencies back from the output determines the proof’s scope. Share inputs by ID and weights by matrix, check products together by dimension and group range relations by common short digits. Each can use its own granularity. Measure total work in at least the following categories.

- Registration and per-model storage. Separate public bindings, private opening data and values recomputed for the next proof.
- The trace of a known sequence. Distinguish intervals requiring all rows, intervals requiring only the preceding layer and digits read again later.
- The public boundary and online commitments. Compare operations recomputed by the verifier, auxiliary values sent over the wire and operations represented in the short witness.
- Challenges after all bindings are in place, sum checks and Akita openings. For each required downstream read, determine what the existing Fold can eliminate.

Repeat the question for [multiple positions](I0084-causal.md). Making more auxiliary values public increases the verifier’s nonlinear work. A split that works in a small experiment may therefore change for the full 1,024 tokens.
