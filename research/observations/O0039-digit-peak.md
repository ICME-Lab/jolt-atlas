---
id: O0039
from: [I0115, I0123, I0127, I0172, I0173, I0174, I0176, O0038]
keywords: [verifier footprint, Qwen3-0.6B, octal coefficients, plane, live memory, public input, materialization]
---

# A verifier peak survives removing the largest Akita prefix

In a first replay of p1001 using the two-opening late-table proof, changing only the last Akita scan from the direct prefix to pages left the process peak around 270 MB in both cases. The replay used the host verifier, four threads, terminal attention projections, and a fixed prefix of 1,001 decisions after 24 prompt tokens. The [boundary samples](../../bench/akita-opening-chain/results/terminal-digits/initial.csv) from the Metal-enabled executable with the ordinary direct verifier locate the 271,025,536 B high water mark at the return from `inputs`. Both direct setups were built later. These preliminary replays ran alongside offline catalog generation. They establish no timings.

The original input routine builds three public coefficient vectors and copies them into separate tables. In the [local source](../../bench/akita-opening-chain/research/qwen-fold/response.rs) these are the low linear coefficient, the offset and the quadratic coefficient. The full prefix has 156 tables of 16,384 planes. At 16 B per extension element these three vectors account for 122,683,392 B per set and two sets account for 245,366,784 B during the copy. This arithmetic does not isolate allocator overhead.

For paired digits, the offset is always zero. The quadratic coefficient is zero in the active prefix and a constant in the padding. Every main linear coefficient has one of three short patterns with a repeated time weight. The winner correction has a separate sparse representation.
