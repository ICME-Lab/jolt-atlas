---
id: I0136
from: [I0001, I0088, I0094, I0101, I0114, I0115, I0129, I0135, F0578]
keywords: [CommitmentSource, centered digits, exact extrema, 3-bit packing, BitWeaving, early termination]
---

# Which locations must we read to find the exact minimum and maximum of a 3-bit region?

Akita's [CommitmentSource](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-cpu-backend/src/commitment/source.rs) must return the exact negative and positive extents of each centered input. Upstream signed_blocks includes zero in the extrema. A declared range bound alone cannot meet this contract. Draw on [BitWeaving](https://www.cs.albany.edu/~jhh/courses/readings/li.sigmod13.scan.pdf) for packed-word comparisons and early search termination.

Here 3 bytes hold 8 signed digits. Every bit pattern decodes into [−4,3]. Once the inspected portion contains both −4 and 3, the extrema are fixed regardless of the remaining values or their order. Use this only within the centering interval. If either endpoint is missing, fall back to the upstream test for that table. A mask marking the least significant bit of each 3-bit group can test groups simultaneously for all zeros or all ones.

In H the first plane encodes a binary sign. No amount of reading in this plane will reach the upper endpoint. Advance 3 planes to the first plane with 8 possible values. D starts with low numerical digits. Regardless of table shape or padding, stop early only after finding both values.

Only the honest prover's inspection of commitment inputs benefits. Retain the range polynomial check against a malicious prover. Short-circuiting saves little if the implementation runs the normal input decoder again after reading extrema. Combine it with the external matrix product in [I0135](I0135-inner.md).

## Amount read

[Lean](../Akita/Extrema.lean) covers the 3-bit masks, signed decoding and exact extrema once both endpoints occur. The [records for all 714 tables](../../bench/akita-opening-chain/results/qwen3-fold/reach.csv) allow up to 256 words per table at 3 bytes each. Even successful probes were compared with the full upstream scan.

| Request with 1,024 positions | Tables | Early exits | Full scans | Probe bytes | Full-scan bytes |
|---|---:|---:|---:|---:|---:|
| With representatives | 246 | 245 | 1 | 6,219 | 6,291,456 |
| Full vocabulary | 270 | 270 | 0 | 6,528 | 0 |
| Stop after 8 predictions | 198 | 189 | 9 | 9,324 | 56,623,104 |

These byte counts measure the logical size of packed words. Matrix products and other reads remain, and actual GPU memory traffic can differ. Upstream returned (0,0) on all 10 tables that needed a full scan. They were padding in D. These give concrete counterexamples to hard-coding (4,3) from the start. See the [timings in I0137](I0137-rational.md).
