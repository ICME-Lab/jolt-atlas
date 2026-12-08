# B300 column fold through Flock handoff diagnostics

- GPU: NVIDIA B300 SXM6 PC, 595.112.07, 275040 MiB

- Device copy reference: 6485 GB/s of reads plus writes.

## r13-c7

- baseline: 6.112 ms median, 7.762 ms first, 14 MiB resident, World input, matching World post-GKR reference, matching World and Flock ring reference.
- fold-tables: 6.100 ms median, 7.780 ms first, 14 MiB resident, World input, -0.012 ms and +0 MiB, matching opening records, matching World post-GKR reference, matching World and Flock ring reference.
- shared-xor: 6.079 ms median, 8.009 ms first, 14 MiB resident, World input, -0.034 ms and +0 MiB, matching opening records, matching World post-GKR reference, matching World and Flock ring reference.
- dense-tiles: 6.109 ms median, 7.778 ms first, 14 MiB resident, World input, -0.003 ms and +0 MiB, matching opening records, matching World post-GKR reference, matching World and Flock ring reference.
- combined: 6.059 ms median, 7.781 ms first, 14 MiB resident, World input, -0.053 ms and +0 MiB, matching opening records, matching World post-GKR reference, matching World and Flock ring reference.

## r7-c14

- baseline: 5.107 ms median, 6.676 ms first, 16 MiB resident, World input, matching World post-GKR reference, matching World and Flock ring reference.
- fold-tables: 5.076 ms median, 6.654 ms first, 16 MiB resident, World input, -0.031 ms and +0 MiB, matching opening records, matching World post-GKR reference, matching World and Flock ring reference.
- shared-xor: 4.858 ms median, 6.566 ms first, 16 MiB resident, World input, -0.249 ms and +0 MiB, matching opening records, matching World post-GKR reference, matching World and Flock ring reference.
- dense-tiles: 5.464 ms median, 7.079 ms first, 16 MiB resident, World input, +0.357 ms and +0 MiB, matching opening records, matching World post-GKR reference, matching World and Flock ring reference.
- combined: 5.183 ms median, 6.889 ms first, 16 MiB resident, World input, +0.076 ms and +0 MiB, matching opening records, matching World post-GKR reference, matching World and Flock ring reference.

## r14-c21

- baseline: 3233.831 ms median, 3248.529 ms first, 139918 MiB resident, World input.
- fold-tables: 2658.939 ms median, 2673.724 ms first, 139918 MiB resident, World input, -574.893 ms and +0 MiB, matching opening records.
- shared-xor: 2624.909 ms median, 2639.932 ms first, 139918 MiB resident, World input, -608.922 ms and +0 MiB, matching opening records.
- dense-tiles: 3044.399 ms median, 3058.171 ms first, 139918 MiB resident, World input, -189.432 ms and +0 MiB, matching opening records.
- combined: 1860.131 ms median, 1874.970 ms first, 139918 MiB resident, World input, -1373.700 ms and +0 MiB, matching opening records.
- baseline trace: raw trace saved.
  - Post-GKR 20.456 ms, including row projection 14.381, row rounds 0.389, column contraction 5.019, column rounds 0.666.
  - Ring switch and basis 19.470 ms.
  - Overlapped digest ready at 14.275 ms.
  - Column binding 101.460 ms, tree waiting for it 0.000 ms.
- fold-tables trace: raw trace saved.
  - Post-GKR 20.462 ms, including row projection 14.389, row rounds 0.389, column contraction 5.020, column rounds 0.665.
  - Ring switch and basis 19.471 ms.
  - Overlapped digest ready at 14.283 ms.
  - Column binding 101.541 ms, tree waiting for it 0.000 ms.
- shared-xor trace: raw trace saved.
  - Post-GKR 20.474 ms, including row projection 14.398, row rounds 0.389, column contraction 5.021, column rounds 0.666.
  - Ring switch and basis 19.482 ms.
  - Overlapped digest ready at 14.291 ms.
  - Column binding 101.586 ms, tree waiting for it 0.000 ms.
- dense-tiles trace: raw trace saved.
  - Post-GKR 20.464 ms, including row projection 14.389, row rounds 0.389, column contraction 5.021, column rounds 0.665.
  - Ring switch and basis 19.480 ms.
  - Overlapped digest ready at 14.282 ms.
  - Column binding 101.540 ms, tree waiting for it 0.000 ms.
- combined trace: raw trace saved.
  - Post-GKR 20.461 ms, including row projection 14.389, row rounds 0.389, column contraction 5.017, column rounds 0.665.
  - Ring switch and basis 19.474 ms.
  - Overlapped digest ready at 14.282 ms.
  - Column binding 101.485 ms, tree waiting for it 0.000 ms.

## r21-c14

- baseline: 3273.389 ms median, 3289.404 ms first, 140332 MiB resident, World input.
- fold-tables: 2690.599 ms median, 2706.291 ms first, 140332 MiB resident, World input, -582.791 ms and +0 MiB, matching opening records.
- shared-xor: 2663.993 ms median, 2679.484 ms first, 140332 MiB resident, World input, -609.396 ms and +0 MiB, matching opening records.
- dense-tiles: 3083.969 ms median, 3099.501 ms first, 140330 MiB resident, World input, -189.421 ms and -2 MiB, matching opening records.
- combined: 1891.691 ms median, 1907.287 ms first, 140330 MiB resident, World input, -1381.698 ms and -2 MiB, matching opening records.
- baseline trace: raw trace saved.
  - Post-GKR 27.833 ms, including row projection 14.503, row rounds 0.710, column contraction 12.257, column rounds 0.364.
  - Ring switch and basis 6.814 ms.
  - Overlapped digest ready at 14.553 ms.
  - Column binding 0.236 ms, tree waiting for it 0.000 ms.
- fold-tables trace: raw trace saved.
  - Post-GKR 27.832 ms, including row projection 14.496, row rounds 0.714, column contraction 12.257, column rounds 0.365.
  - Ring switch and basis 6.812 ms.
  - Overlapped digest ready at 14.552 ms.
  - Column binding 0.235 ms, tree waiting for it 0.000 ms.
- shared-xor trace: raw trace saved.
  - Post-GKR 27.833 ms, including row projection 14.497, row rounds 0.712, column contraction 12.260, column rounds 0.364.
  - Ring switch and basis 6.812 ms.
  - Overlapped digest ready at 14.550 ms.
  - Column binding 0.236 ms, tree waiting for it 0.000 ms.
- dense-tiles trace: raw trace saved.
  - Post-GKR 27.832 ms, including row projection 14.499, row rounds 0.711, column contraction 12.258, column rounds 0.365.
  - Ring switch and basis 6.813 ms.
  - Overlapped digest ready at 14.551 ms.
  - Column binding 0.236 ms, tree waiting for it 0.000 ms.
- combined trace: raw trace saved.
  - Post-GKR 27.830 ms, including row projection 14.497, row rounds 0.710, column contraction 12.258, column rounds 0.364.
  - Ring switch and basis 6.814 ms.
  - Overlapped digest ready at 14.549 ms.
  - Column binding 0.236 ms, tree waiting for it 0.000 ms.
