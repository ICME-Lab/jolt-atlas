---
id: I0203
from: [I0001, I0200, I0202, F1332, F1333, O0055]
keywords: [CUDA, Keccak, Spongefish, Akita, proof of work, nonce search, warp shuffle, Fiat-Shamir, grinding]
---

# How much does a stronger challenge cost on a GPU?

[O0055](../observations/O0055-device-level.md) suggests measuring the serial response separately from arithmetic. A single transcript needs one low-latency permutation. A work check has a large set of candidate nonces sharing the same fixed state. Can we schedule these two operations differently and reproduce the original wire format and every subsequent challenge?

Reuse the overwrite duplex in [the grouped CUDA implementation](../../cuda/qwen/build/akita-grouped/duplex.cuh), the [Jolt work step](https://github.com/a16z/jolt/blob/25d87ba68bde9f4a85ac986f5487b2e7b7db2699/crates/jolt-transcript/src/pow.rs) and the [Keccak permutation](https://csrc.nist.gov/pubs/fips/202/final). [Warp-Keccak §5.1](https://opencryptology.org/2026/2538.pdf#page=16) maps a single state to lanes. [NVIDIA's hash measurements](https://nvidia.github.io/cuPQC/blogs/hash-rates/) concern throughput on many independent inputs. A standard padded hash has different byte semantics from the transcript. For the serial challenge compare the five subgroup reductions to full-warp XOR from fixed offsets. For search also test one register state per thread on the same public prefix. Keep the original seven-bit nonce slack and exactly one work word before the field responses when the price is positive.

Prove why a strided concurrent search with a decreasing bound returns the least hit, even with delayed visibility. The verifier only needs a valid hit. Check the canonical bytes on the stock host, replay the receipt, stress the boundary at a full absorbing block and follow the challenges through a further exchange. Measure both resident and synchronized costs at several prices. Distinguish throughput on a large grid from the cost of scheduling a fresh work step, nonce variation from device noise and a per-query bound from a complete security claim.

## Results

[F1344–F1352](../Akita/DuplexWork.lean) separate the parity identity and the completed search invariant. [O0056](../observations/O0056-cyclic-parity.md) measures serial latency and full final levels, and [O0057](../observations/O0057-shift-cost.md) measures the work schedules. The [reproduction instructions](../../bench/akita-opening-chain/research/cuda-duplex/README.md) include the stock host replay.
