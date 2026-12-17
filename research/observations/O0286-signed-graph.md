---
id: O0286
from: [I0587, O0055, E04149, E04151, E04152]
keywords: [H100, Akita, singleton, CUDA Graphs, proof of work, Fiat-Shamir, signed digit, recursive opening]
---

# A signed singleton with full round work can be opened on device

The [control](../../qwen3-proof/device/fixture.cu) filled a signed table with the unsigned low sixteen bits of `i XOR (i >> 16)` minus 32768. Each bit's extension at its two coordinates is a + b − 2ab. Three replays per size changed both the claim and the session on device. A [separate reader](../../bench/akita-opening-chain/research/qwen3-device/openings.py) checked that formula, equality of the root across replays, and the ordinary pinned Akita proof. All 12 passed. Changing one payload bit, the value or the binding caused 36 rejections.

[Median intervals](../../bench/akita-opening-chain/results/qwen3-device/controls/openings.csv) on [one H100](../../bench/akita-opening-chain/results/qwen3-device/controls/machine.json) use CUDA events and include the graph handoffs. The device usage column is the change in free memory between a fresh context and all allocations for one size, including a canonical 64-bit source. It is not a sampled high water mark.

| Variables | Fill and commit, ms | Claim and open, ms | Device usage, GiB |
|---:|---:|---:|---:|
| 23 | 1.389 | 63.442 | 1.17 |
| 26 | 8.349 | 79.705 | 2.18 |
| 29 | 56.951 | 102.739 | 6.30 |
| 30 | 117.777 | 121.323 | 10.62 |

Every root was 256 bytes. Native proof lengths ranged from 71540 to 75122 bytes. [The adapter](../../qwen3-proof/device/round-work.patch) keeps the additional nonces in the original round order. Its supported round targets are checked during [export](../../qwen3-proof/native/src/stack.rs). The host enqueues the prepared sequence, synchronizes at completion and reads the control. The analytic claim costs little. An application must still prove its reduction to this claim, bind the actual commitment and assemble all bytes, including the public disclosures.
