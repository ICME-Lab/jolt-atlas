---
id: O0004
from: [I0145]
keywords: [Qwen3-0.6B, single-head attention, multilinear evaluation, Akita opening, public inputs, proof size]
---

# The opening and public inputs dominated traffic in a single-head proof that avoids recomputing all pairs

We used Qwen3-0.6B Q10 with 1,024 positions and head width 128. For each of p1024, pmax and wiki00, we selected layers 0, 13 and 27 and heads 0 and 15 in each. The verifier received normalized and rotated Q,K along with V and the integer table, and checked one multilinear evaluation of the rounded output. All 18 cases passed independent verification.

The median proof size was 91,371.5 bytes and the median Akita opening size was 71,379.5 bytes. Public inputs added 1,572,928 bytes. The full proof already omits the rounded output, so adding this procedure alone cannot shrink the existing public projections. The cost of batching heads remains unmeasured.

See [sizes, timings and hashes for 18 cases](../../bench/akita-opening-chain/results/attention/head.csv) and [standalone replay samples and verification instructions](../../bench/akita-opening-chain/research/attention/README.md).
