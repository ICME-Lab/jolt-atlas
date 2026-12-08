# B300 column fold and GKR diagnostics

- GPU: NVIDIA B300 SXM6 PC, 595.112.07, 275040 MiB

- Device copy reference: 6493 GB/s of reads plus writes.

## r13-c7

- baseline: 5.369 ms median, 6.565 ms first, 14 MiB resident, World input.
- tail-256: 5.369 ms median, 6.610 ms first, 14 MiB resident, World input, -0.001 ms saved, matching proof.
- baseline trace: ok.
  - layer tails: 3.237 ms.
  - final reduction and transcript: 1.362 ms.
  - dense rounds: 0.236 ms.
  - column transcript: 0.229 ms.
  - equality weights: 0.091 ms.
  - compressed first rounds: 0.065 ms.
  - packed folds and expansion: 0.060 ms.
  - output weights: 0.018 ms.
  - product tree: 0.015 ms.
  - integer column sums: 0.015 ms.
  - lookup tables: 0.010 ms.
  - partial reduction: 0.006 ms.
  - row exponentiation: 0.006 ms.
  - reset and transpose: 0.005 ms.
  - Between kernel nodes: 0.028 ms.

## r20-c12

- baseline: 425.441 ms median, 429.683 ms first, 17728 MiB resident, World input.
- tail-256: 425.310 ms median, 429.546 ms first, 17728 MiB resident, World input, +0.131 ms saved, matching proof.
- baseline trace: ok.
  - packed folds and expansion: 160.135 ms.
  - dense rounds: 125.054 ms.
  - compressed first rounds: 100.458 ms.
  - product tree: 12.180 ms.
  - integer column sums: 7.304 ms.
  - column transcript: 6.870 ms.
  - layer tails: 6.451 ms.
  - final reduction and transcript: 5.273 ms.
  - reset and transpose: 0.586 ms.
  - equality weights: 0.323 ms.
  - partial reduction: 0.281 ms.
  - lookup tables: 0.138 ms.
  - row exponentiation: 0.098 ms.
  - output weights: 0.054 ms.
  - Between kernel nodes: 0.107 ms.

## r21-c13

- baseline: 1641.961 ms median, 1649.696 ms first, 70408 MiB resident, World input.
- baseline trace: ok.
  - packed folds and expansion: 633.548 ms.
  - dense rounds: 499.134 ms.
  - compressed first rounds: 401.198 ms.
  - product tree: 48.657 ms.
  - integer column sums: 29.174 ms.
  - column transcript: 13.692 ms.
  - layer tails: 6.885 ms.
  - final reduction and transcript: 6.245 ms.
  - reset and transpose: 2.343 ms.
  - partial reduction: 0.603 ms.
  - equality weights: 0.400 ms.
  - lookup tables: 0.264 ms.
  - row exponentiation: 0.193 ms.
  - output weights: 0.081 ms.
  - Between kernel nodes: 0.130 ms.

## r21-c14

- baseline: 3264.991 ms median, 3279.885 ms first, 140330 MiB resident, World input.
- baseline trace: ok.
  - packed folds and expansion: 1266.388 ms.
  - dense rounds: 994.055 ms.
  - compressed first rounds: 801.548 ms.
  - product tree: 97.246 ms.
  - integer column sums: 58.318 ms.
  - column transcript: 27.458 ms.
  - layer tails: 6.838 ms.
  - final reduction and transcript: 6.812 ms.
  - reset and transpose: 4.729 ms.
  - partial reduction: 0.942 ms.
  - equality weights: 0.436 ms.
  - lookup tables: 0.263 ms.
  - row exponentiation: 0.193 ms.
  - output weights: 0.081 ms.
  - Between kernel nodes: 0.144 ms.

## r25-c7

- baseline: 653.975 ms median, 659.435 ms first, 25608 MiB resident, World input.
- baseline trace: ok.
  - compressed first rounds: 224.650 ms.
  - packed folds and expansion: 219.448 ms.
  - dense rounds: 163.209 ms.
  - product tree: 12.187 ms.
  - integer column sums: 11.918 ms.
  - layer tails: 6.414 ms.
  - final reduction and transcript: 6.329 ms.
  - lookup tables: 4.109 ms.
  - row exponentiation: 3.025 ms.
  - output weights: 0.801 ms.
  - reset and transpose: 0.586 ms.
  - equality weights: 0.528 ms.
  - partial reduction: 0.495 ms.
  - column transcript: 0.234 ms.
  - Between kernel nodes: 0.127 ms.

## Baseline trace difference, r25-c7 minus r20-c12

- compressed first rounds: +124.192 ms.
- packed folds and expansion: +59.313 ms.
- dense rounds: +38.155 ms.
- column transcript: -6.635 ms.
- integer column sums: +4.613 ms.
- lookup tables: +3.971 ms.
- row exponentiation: +2.927 ms.
- final reduction and transcript: +1.056 ms.
- output weights: +0.747 ms.
- partial reduction: +0.213 ms.
- equality weights: +0.205 ms.
- layer tails: -0.037 ms.
- between kernel nodes: +0.020 ms.
- product tree: +0.007 ms.
- reset and transpose: -0.000 ms.

## Baseline trace difference, r21-c14 minus r21-c13

- packed folds and expansion: +632.840 ms.
- dense rounds: +494.921 ms.
- compressed first rounds: +400.350 ms.
- product tree: +48.589 ms.
- integer column sums: +29.145 ms.
- column transcript: +13.766 ms.
- reset and transpose: +2.386 ms.
- final reduction and transcript: +0.567 ms.
- partial reduction: +0.339 ms.
- layer tails: -0.047 ms.
- equality weights: +0.036 ms.
- between kernel nodes: +0.013 ms.
- lookup tables: -0.001 ms.
- output weights: +0.000 ms.
- row exponentiation: +0.000 ms.
