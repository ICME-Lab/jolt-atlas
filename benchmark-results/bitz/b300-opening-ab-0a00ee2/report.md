# B300 column fold through Flock handoff diagnostics

- GPU: NVIDIA B300 SXM6 PC, 595.112.07, 275040 MiB

- Device copy reference: 6513 GB/s of reads plus writes.

## r13-c7

- baseline: 6.339 ms median, 8.104 ms first, 14 MiB resident, World input, matching World post-GKR reference, matching World and Flock ring reference.
- prefix: 6.308 ms median, 8.033 ms first, 14 MiB resident, World input, packed inner product 0.030 ms, device through inner product 6.331 ms, -0.031 ms and +0 MiB, matching proof and column records, matching World post-GKR reference, matching World and Flock ring reference.
- deferred: 6.308 ms median, 8.173 ms first, 14 MiB resident, World input, packed inner product 0.036 ms, device through inner product 6.336 ms, -0.030 ms and +0 MiB, matching proof and column records, matching World post-GKR reference, matching World and Flock ring reference.
- prefix trace: raw trace saved.
  - Post-GKR 0.599 ms, including row projection 0.008, row rounds 0.390, column contraction 0.018, column rounds 0.182.
  - Ring switch and basis 0.359 ms.
  - Overlapped digest ready at 0.058 ms.
  - Column SHAKE128 0.232 ms, tree waiting for it 0.194 ms.

## r16-c7

- baseline: 9.277 ms median, 11.344 ms first, 58 MiB resident, World input, matching World post-GKR reference, matching World and Flock ring reference.
- prefix: 9.225 ms median, 11.447 ms first, 58 MiB resident, World input, packed inner product 0.028 ms, device through inner product 9.247 ms, -0.052 ms and +0 MiB, matching proof and column records, matching World post-GKR reference, matching World and Flock ring reference.
- deferred: 9.220 ms median, 11.347 ms first, 58 MiB resident, World input, packed inner product 0.038 ms, device through inner product 9.251 ms, -0.057 ms and +0 MiB, matching proof and column records, matching World post-GKR reference, matching World and Flock ring reference.
- prefix trace: raw trace saved.
  - Post-GKR 0.722 ms, including row projection 0.015, row rounds 0.499, column contraction 0.027, column rounds 0.181.
  - Ring switch and basis 0.371 ms.
  - Overlapped digest ready at 0.080 ms.
  - Column SHAKE128 0.243 ms, tree waiting for it 0.172 ms.

## r7-c14

- baseline: 32.416 ms median, 33.854 ms first, 16 MiB resident, World input, matching World post-GKR reference, matching World and Flock ring reference.
- prefix: 32.023 ms median, 33.561 ms first, 16 MiB resident, World input, packed inner product 0.032 ms, device through inner product 32.047 ms, -0.393 ms and +0 MiB, matching proof and column records, matching World post-GKR reference, matching World and Flock ring reference.
- deferred: 32.016 ms median, 33.525 ms first, 16 MiB resident, World input, packed inner product 0.033 ms, device through inner product 32.042 ms, -0.400 ms and +0 MiB, matching proof and column records, matching World post-GKR reference, matching World and Flock ring reference.
- prefix trace: raw trace saved.
  - Post-GKR 0.636 ms, including row projection 0.054, row rounds 0.210, column contraction 0.026, column rounds 0.346.
  - Ring switch and basis 0.383 ms.
  - Overlapped digest ready at 0.065 ms.
  - Column SHAKE128 26.960 ms, tree waiting for it 26.933 ms.

## r14-c21

- baseline: 6737.392 ms median, 6755.805 ms first, 139916 MiB resident, World input.
- prefix: 6648.135 ms median, 6662.236 ms first, 139916 MiB resident, World input, packed inner product 3.187 ms, device through inner product 6651.253 ms, -89.258 ms and +0 MiB, matching GKR target.
- deferred: 6641.540 ms median, 6656.844 ms first, 139916 MiB resident, World input, packed inner product 9.440 ms, device through inner product 6650.935 ms, -95.852 ms and +0 MiB, matching GKR target.
- prefix trace: raw trace saved.
  - Post-GKR 20.486 ms, including row projection 14.399, row rounds 0.392, column contraction 5.022, column rounds 0.673.
  - Ring switch and basis 19.453 ms.
  - Overlapped digest ready at 14.292 ms.
  - Column SHAKE128 3515.439 ms, tree waiting for it 3413.234 ms.

## r21-c14

- baseline: 3301.939 ms median, 3316.692 ms first, 140332 MiB resident, World input.
- prefix: 3274.187 ms median, 3288.596 ms first, 140332 MiB resident, World input, packed inner product 3.259 ms, device through inner product 3277.407 ms, -27.752 ms and +0 MiB, matching GKR target.
- deferred: 3267.541 ms median, 3281.954 ms first, 140332 MiB resident, World input, packed inner product 9.370 ms, device through inner product 3276.865 ms, -34.398 ms and +0 MiB, matching GKR target.
- prefix trace: raw trace saved.
  - Post-GKR 27.872 ms, including row projection 14.509, row rounds 0.725, column contraction 12.268, column rounds 0.370.
  - Ring switch and basis 6.852 ms.
  - Overlapped digest ready at 14.566 ms.
  - Column SHAKE128 40.384 ms, tree waiting for it 0.000 ms.
