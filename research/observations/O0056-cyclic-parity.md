---
id: O0056
from: [I0200, I0203, F1344, O0055]
keywords: [H100, warp shuffle, Keccak, sponge, serial latency, product trees, weighted sumcheck]
---

# Five-word parity changed the cost of a serial challenge

On one H100 80GB HBM3 with driver 13020, the [serial comparison](../../bench/akita-opening-chain/results/cuda-duplex/serial.csv) changed only the five-word column parity of the Akita overwrite duplex. A single warp on a 512-permutation chain used 18.029 μs per permutation with subgroup reductions and 2.833 μs with three cyclic shuffles of 64-bit words. All 25 final words matched on every tested chain length. Each median uses 24 ordered blocks on one GPU.

[Four full-level passes](../../bench/akita-opening-chain/results/cuda-duplex/levels.csv) used the fixed public synthetic corpus in cyclic, original, original, cyclic order. Every proof, draw and final value matched the [host-checked files](../../bench/akita-opening-chain/results/cuda-leaves/checks.csv). On the [eleven-tree shape](../../bench/akita-opening-chain/results/cuda-duplex/mix.csv) the sum of two-round replay medians fell from 26.327 to 21.345 ms. Three-round replay changed from 26.614 to 21.625 ms. The sum is for the final scalar levels only. It omits old-point preparation, earlier levels, full fraction trees, verification and the PCS. It cannot be extrapolated from the serial ratio alone.
