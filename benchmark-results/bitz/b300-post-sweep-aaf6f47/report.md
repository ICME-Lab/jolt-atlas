# B300 column fold through post-GKR diagnostics

- GPU: NVIDIA B300 SXM6 PC, 595.112.07, 275040 MiB

- Device copy reference: 6500 GB/s of reads plus writes.

## r13-c7

- baseline: 5.370 ms median, 6.532 ms first, 14 MiB resident, World input.
- post: 6.061 ms median, 7.805 ms first, 14 MiB resident, World input, +0.691 ms and +0 MiB, matching proof and column records, matching World post-GKR reference.
- post trace: ok.
  - Post-GKR total 0.690 ms, packed 0.270, expansion 0.037, dense 0.180, tail 0.204.
  - Overlapped digest ready at 0.072 ms.
  - Logical bytes from the kernels' value layout: 0.00 GiB packed reads, 0.00 GiB expansion, 0.00 GiB dense reads and writes.
  - layer tails: 3.239 ms.
  - final reduction and transcript: 1.363 ms.
  - post reduction and transcript: 0.311 ms.
  - dense rounds: 0.236 ms.
  - column transcript: 0.229 ms.
  - post tail: 0.204 ms.
  - equality weights: 0.091 ms.
  - post packed rounds: 0.073 ms.
  - compressed first rounds: 0.066 ms.
  - packed folds and expansion: 0.061 ms.
  - post statement digest: 0.057 ms.
  - post dense rounds: 0.034 ms.
  - output weights: 0.017 ms.
  - integer column sums: 0.015 ms.
  - product tree: 0.015 ms.
  - post expansion and transpose: 0.012 ms.
  - lookup tables: 0.010 ms.
  - partial reduction: 0.006 ms.
  - row exponentiation: 0.006 ms.
  - reset and transpose: 0.004 ms.
  - post timestamps: 0.001 ms.
  - Between kernel nodes: 0.036 ms.

## r20-c12

- baseline: 425.754 ms median, 429.560 ms first, 17728 MiB resident, World input.
- post: 602.539 ms median, 607.649 ms first, 17728 MiB resident, World input, +176.785 ms and +0 MiB, matching GKR target.
- post trace: ok.
  - Post-GKR total 176.849 ms, packed 167.853, expansion 3.529, dense 5.264, tail 0.204.
  - Overlapped digest ready at 70.878 ms.
  - Logical bytes from the kernels' value layout: 2.50 GiB packed reads, 2.50 GiB expansion, 6.00 GiB dense reads and writes.
  - post packed rounds: 167.603 ms.
  - packed folds and expansion: 160.228 ms.
  - dense rounds: 125.130 ms.
  - compressed first rounds: 100.533 ms.
  - product tree: 12.182 ms.
  - integer column sums: 7.308 ms.
  - column transcript: 6.872 ms.
  - layer tails: 6.452 ms.
  - final reduction and transcript: 5.274 ms.
  - post dense rounds: 4.753 ms.
  - post expansion and transpose: 3.487 ms.
  - post reduction and transcript: 0.789 ms.
  - reset and transpose: 0.587 ms.
  - equality weights: 0.327 ms.
  - partial reduction: 0.280 ms.
  - post tail: 0.205 ms.
  - post statement digest: 0.149 ms.
  - lookup tables: 0.138 ms.
  - row exponentiation: 0.098 ms.
  - output weights: 0.054 ms.
  - post timestamps: 0.001 ms.
  - Between kernel nodes: 0.121 ms.

## r21-c13

- baseline: 1642.858 ms median, 1658.524 ms first, 70408 MiB resident, World input.
- post: 2347.257 ms median, 2355.116 ms first, 70408 MiB resident, World input, +704.400 ms and +0 MiB, matching GKR target.
- post trace: ok.
  - Post-GKR total 704.123 ms, packed 670.735, expansion 13.882, dense 19.299, tail 0.206.
  - Overlapped digest ready at 283.182 ms.
  - Logical bytes from the kernels' value layout: 10.00 GiB packed reads, 10.00 GiB expansion, 24.00 GiB dense reads and writes.
  - post packed rounds: 670.505 ms.
  - packed folds and expansion: 633.702 ms.
  - dense rounds: 499.443 ms.
  - compressed first rounds: 401.276 ms.
  - product tree: 48.720 ms.
  - integer column sums: 29.204 ms.
  - post dense rounds: 18.692 ms.
  - post expansion and transpose: 13.841 ms.
  - column transcript: 13.713 ms.
  - layer tails: 6.891 ms.
  - final reduction and transcript: 6.250 ms.
  - reset and transpose: 2.347 ms.
  - post reduction and transcript: 0.868 ms.
  - partial reduction: 0.603 ms.
  - equality weights: 0.397 ms.
  - lookup tables: 0.264 ms.
  - post tail: 0.206 ms.
  - row exponentiation: 0.193 ms.
  - post statement digest: 0.161 ms.
  - output weights: 0.080 ms.
  - post timestamps: 0.001 ms.
  - Between kernel nodes: 0.146 ms.

## r21-c14

- baseline: 3266.916 ms median, 3280.406 ms first, 140330 MiB resident, World input.
- post: 4674.456 ms median, 4689.151 ms first, 140332 MiB resident, World input, +1407.540 ms and +2 MiB, matching GKR target.
- post trace: ok.
  - Post-GKR total 1407.676 ms, packed 1341.920, expansion 27.627, dense 37.924, tail 0.205.
  - Overlapped digest ready at 566.680 ms.
  - Logical bytes from the kernels' value layout: 20.00 GiB packed reads, 20.00 GiB expansion, 48.00 GiB dense reads and writes.
  - post packed rounds: 1341.692 ms.
  - packed folds and expansion: 1266.705 ms.
  - dense rounds: 995.053 ms.
  - compressed first rounds: 802.250 ms.
  - product tree: 97.400 ms.
  - integer column sums: 58.347 ms.
  - post dense rounds: 37.278 ms.
  - post expansion and transpose: 27.585 ms.
  - column transcript: 27.491 ms.
  - layer tails: 6.836 ms.
  - final reduction and transcript: 6.816 ms.
  - reset and transpose: 4.734 ms.
  - partial reduction: 0.944 ms.
  - post reduction and transcript: 0.909 ms.
  - equality weights: 0.442 ms.
  - lookup tables: 0.263 ms.
  - post tail: 0.205 ms.
  - row exponentiation: 0.193 ms.
  - post statement digest: 0.166 ms.
  - output weights: 0.081 ms.
  - post timestamps: 0.001 ms.
  - Between kernel nodes: 0.159 ms.

## r25-c7

- baseline: 654.223 ms median, 661.070 ms first, 25608 MiB resident, World input.
- post: 832.818 ms median, 837.571 ms first, 25608 MiB resident, World input, +178.595 ms and +0 MiB, matching GKR target.
- post trace: ok.
  - Post-GKR total 177.204 ms, packed 168.237, expansion 3.474, dense 5.306, tail 0.187.
  - Overlapped digest ready at 71.429 ms.
  - Logical bytes from the kernels' value layout: 2.50 GiB packed reads, 2.50 GiB expansion, 6.00 GiB dense reads and writes.
  - compressed first rounds: 224.690 ms.
  - packed folds and expansion: 219.425 ms.
  - post packed rounds: 168.018 ms.
  - dense rounds: 163.293 ms.
  - product tree: 12.192 ms.
  - integer column sums: 11.936 ms.
  - layer tails: 6.390 ms.
  - final reduction and transcript: 6.331 ms.
  - post dense rounds: 4.770 ms.
  - lookup tables: 4.110 ms.
  - post expansion and transpose: 3.420 ms.
  - row exponentiation: 3.026 ms.
  - output weights: 0.802 ms.
  - post reduction and transcript: 0.795 ms.
  - post statement digest: 0.713 ms.
  - reset and transpose: 0.586 ms.
  - equality weights: 0.525 ms.
  - partial reduction: 0.493 ms.
  - column transcript: 0.234 ms.
  - post tail: 0.187 ms.
  - post timestamps: 0.001 ms.
  - Between kernel nodes: 0.141 ms.

## r8-c12

- baseline: 10.995 ms median, 12.043 ms first, 12 MiB resident, World input.
- post: 11.656 ms median, 13.207 ms first, 12 MiB resident, World input, +0.661 ms and +0 MiB, matching proof and column records, matching World post-GKR reference.
- post trace: ok.
  - Post-GKR total 0.661 ms, packed 0.248, expansion 0.036, dense 0.174, tail 0.203.
  - Overlapped digest ready at 0.052 ms.
  - Logical bytes from the kernels' value layout: 0.00 GiB packed reads, 0.00 GiB expansion, 0.00 GiB dense reads and writes.
  - column transcript: 6.864 ms.
  - layer tails: 2.552 ms.
  - final reduction and transcript: 0.909 ms.
  - compressed first rounds: 0.309 ms.
  - post reduction and transcript: 0.301 ms.
  - post tail: 0.203 ms.
  - dense rounds: 0.160 ms.
  - equality weights: 0.090 ms.
  - post packed rounds: 0.077 ms.
  - packed folds and expansion: 0.054 ms.
  - post statement digest: 0.051 ms.
  - post dense rounds: 0.034 ms.
  - output weights: 0.016 ms.
  - post expansion and transpose: 0.012 ms.
  - product tree: 0.009 ms.
  - lookup tables: 0.007 ms.
  - row exponentiation: 0.006 ms.
  - integer column sums: 0.005 ms.
  - reset and transpose: 0.004 ms.
  - post timestamps: 0.001 ms.
  - Between kernel nodes: 0.028 ms.

## post trace difference, r25-c7 minus r20-c12

- compressed first rounds: +124.157 ms.
- packed folds and expansion: +59.197 ms.
- dense rounds: +38.162 ms.
- column transcript: -6.638 ms.
- integer column sums: +4.628 ms.
- lookup tables: +3.972 ms.
- row exponentiation: +2.929 ms.
- final reduction and transcript: +1.058 ms.
- output weights: +0.748 ms.
- post statement digest: +0.564 ms.
- post packed rounds: +0.414 ms.
- partial reduction: +0.213 ms.
- equality weights: +0.198 ms.
- post expansion and transpose: -0.067 ms.
- layer tails: -0.062 ms.
- between kernel nodes: +0.019 ms.
- post dense rounds: +0.018 ms.
- post tail: -0.017 ms.
- product tree: +0.009 ms.
- post reduction and transcript: +0.006 ms.
- reset and transpose: -0.001 ms.
- post timestamps: -0.000 ms.

## post trace difference, r21-c14 minus r21-c13

- post packed rounds: +671.187 ms.
- packed folds and expansion: +633.003 ms.
- dense rounds: +495.610 ms.
- compressed first rounds: +400.974 ms.
- product tree: +48.681 ms.
- integer column sums: +29.143 ms.
- post dense rounds: +18.586 ms.
- column transcript: +13.778 ms.
- post expansion and transpose: +13.744 ms.
- reset and transpose: +2.386 ms.
- final reduction and transcript: +0.567 ms.
- partial reduction: +0.342 ms.
- layer tails: -0.055 ms.
- equality weights: +0.045 ms.
- post reduction and transcript: +0.040 ms.
- between kernel nodes: +0.013 ms.
- post statement digest: +0.005 ms.
- post tail: -0.002 ms.
- lookup tables: -0.001 ms.
- output weights: +0.000 ms.
- row exponentiation: +0.000 ms.
- post timestamps: +0.000 ms.
