# B300 Ligerito opening benchmark

Measured on an NVIDIA B300 SXM6 PC with 275,040 MiB and driver 595.112.07.
CUDA build c13b2e6. Results are medians of five warm replays. Time starts
with resident witness and initial commitment artifacts and ends after CUDA
has produced the Ligerito opening records.

- **2^28 bits, 100 profile, 2^17 rows × 2^11 columns.** Prefix 26.979 ms,
  Ligerito 5.424 ms, total device 32.407 ms and wall 32.414 ms.
  Resident allocation was 1,210 MiB. The opening used 85,356 folding PoW
  hashes, zero query PoW hashes and five Ligerito levels.
- **2^22 bits, 100 profile, 2^15 rows × 2^7 columns.** Prefix 7.636 ms,
  Ligerito 2.766 ms and total device 10.404 ms. Resident allocation 34 MiB.
  The GPU opening and continuation matched the CPU World/Flock reference.
- **2^20 bits, 128 profile, 2^13 rows × 2^7 columns.** Prefix 6.035 ms,
  Ligerito 4.262 ms and total device 10.296 ms. Resident allocation 14 MiB.
  The GPU opening and continuation matched the CPU World/Flock reference.

The largest case passed the device ring-basis check. Byte comparisons to the
CPU proof were run on the two smaller cases. The largest case's Ligerito
stage accounts for 16.7% of total device time. The 2^35-bit geometry was outside
this campaign. The reused B300 Pod was stopped after results were retrieved.

## Kernel trace for the 2^28-bit case

One separately profiled replay. Nsight reports 1.631 ms across the five
query-sampling kernels and 1.389 ms across the five Merkle path extraction
kernels. Combined, these took 3.020 ms. It reports 0.613 ms for the PoW
kernels including transcript preparation, candidate search and nonce
absorption. Merkle hashing, additive NTT and transposed NTT together took
about 0.49 ms. These are summed kernel durations from the diagnostic
replay. The five-sample warm medians above come from unprofiled runs.
