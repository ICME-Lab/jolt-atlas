# Maximum-input BitZ opening on B300

CUDA build c40f0b3. NVIDIA B300 SXM6 PC, 275,040 MiB. Both benchmarks used the 100-bit World profile, 2^35 input bits and five warm samples. Inputs and initial commitment data were resident. Initial codeword and Merkle tree generation was outside the timed opening.

- **2^14 rows × 2^21 columns.** Prefix 1860.193 ms, Ligerito 40.766 ms, total 1900.967 ms device / 1900.994 ms wall. Initial codeword and tree setup 89.197 ms. Resident 146.64 GiB (150162 MiB). Folding PoW evaluated 10,553,488 candidates.
- **2^21 rows × 2^14 columns.** Prefix 1891.662 ms, Ligerito 40.728 ms, total 1932.392 ms device / 1932.419 ms wall. Initial codeword and tree setup 89.317 ms. Resident 147.04 GiB (150572 MiB). Folding PoW evaluated 9,195,856 candidates.

Both maximum cases passed the device ring-basis check. The 2^22-bit smoke case validated the GPU-generated initial commitment by matching the opening records and continuation against World/Flock on the CPU. Full maximum-size CPU proof comparison was outside the run.

The B300 Pod was stopped after the results were retrieved.

## Horizontal maximum-size GPU trace

Ligerito kernel durations in a separately profiled replay were 14.84 ms for
forward and transposed additive NTT, 14.03 ms for sumcheck partials and their
final aggregation, 5.39 ms for query sampling and Merkle path gathering,
3.01 ms for Merkle hashing, and 1.26 ms for PoW including seed/nonce transcript
processing. These are summed kernel times, while the opening times above
are medians of unprofiled runs.
