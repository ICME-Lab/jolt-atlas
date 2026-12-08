# B300 GKR diagnostics

- GPU: NVIDIA B300 SXM6 PC, 595.112.07, 275040 MiB

- Device copy reference: 6500 GB/s of reads plus writes.

## r13-c7

- baseline: 5.119 ms median, 6.265 ms first, 18 MiB resident, World input.
- delayed-leaf: 5.126 ms median, 6.285 ms first, 14 MiB resident, World input, -0.007 ms saved, matching proof.
- paired-short-columns: 5.101 ms median, 6.232 ms first, 18 MiB resident, World input, +0.018 ms saved, matching proof.
- tail-256: 5.119 ms median, 6.253 ms first, 18 MiB resident, World input, -0.000 ms saved, matching proof.
- baseline trace: ok.
  - layer tails: 3.261 ms.
  - final reduction and transcript: 1.347 ms.
  - dense rounds: 0.245 ms.
  - equality weights: 0.091 ms.
  - compressed first rounds: 0.066 ms.
  - packed folds and expansion: 0.041 ms.
  - output weights: 0.017 ms.
  - product tree: 0.015 ms.
  - lookup tables: 0.010 ms.
  - partial reduction: 0.006 ms.
  - reset and transpose: 0.001 ms.
  - Between kernel nodes: 0.027 ms.

## r20-c12

- baseline: 397.448 ms median, 403.114 ms first, 34096 MiB resident, synthetic input.
- delayed-leaf: 410.445 ms median, 414.847 ms first, 17712 MiB resident, synthetic input, -12.997 ms saved, matching proof.
- tail-256: 397.323 ms median, 403.417 ms first, 34096 MiB resident, synthetic input, +0.125 ms saved, matching proof.
- baseline trace: ok.
  - dense rounds: 156.417 ms.
  - packed folds and expansion: 116.011 ms.
  - compressed first rounds: 100.546 ms.
  - product tree: 12.179 ms.
  - layer tails: 6.509 ms.
  - final reduction and transcript: 5.163 ms.
  - equality weights: 0.309 ms.
  - partial reduction: 0.280 ms.
  - lookup tables: 0.139 ms.
  - output weights: 0.053 ms.
  - reset and transpose: 0.002 ms.
  - Between kernel nodes: 0.107 ms.

## r21-c13

- baseline: 1545.033 ms median, 1560.451 ms first, 135912 MiB resident, synthetic input.
- delayed-leaf: 1597.942 ms median, 1608.020 ms first, 70376 MiB resident, synthetic input, -52.909 ms saved, matching proof.
- baseline trace: ok.
  - dense rounds: 622.157 ms.
  - packed folds and expansion: 457.724 ms.
  - compressed first rounds: 401.358 ms.
  - product tree: 48.681 ms.
  - layer tails: 6.871 ms.
  - final reduction and transcript: 6.266 ms.
  - partial reduction: 0.598 ms.
  - equality weights: 0.383 ms.
  - lookup tables: 0.267 ms.
  - output weights: 0.080 ms.
  - reset and transpose: 0.002 ms.
  - Between kernel nodes: 0.131 ms.
- delayed-leaf trace: ok.
  - packed folds and expansion: 633.309 ms.
  - dense rounds: 499.537 ms.
  - compressed first rounds: 401.361 ms.
  - product tree: 48.674 ms.
  - layer tails: 6.862 ms.
  - final reduction and transcript: 6.269 ms.
  - partial reduction: 0.596 ms.
  - equality weights: 0.382 ms.
  - lookup tables: 0.268 ms.
  - output weights: 0.081 ms.
  - reset and transpose: 0.002 ms.
  - Between kernel nodes: 0.131 ms.

## r21-c14

- baseline: 3067.470 ms median, 3095.698 ms first, 271372 MiB resident, synthetic input.
- delayed-leaf: 3177.110 ms median, 3195.254 ms first, 140298 MiB resident, synthetic input, -109.639 ms saved, matching proof.
- baseline trace: ok.
  - dense rounds: 1240.347 ms.
  - packed folds and expansion: 911.552 ms.
  - compressed first rounds: 802.159 ms.
  - product tree: 97.332 ms.
  - layer tails: 6.937 ms.
  - final reduction and transcript: 6.759 ms.
  - partial reduction: 0.939 ms.
  - equality weights: 0.420 ms.
  - lookup tables: 0.265 ms.
  - output weights: 0.081 ms.
  - reset and transpose: 0.002 ms.
  - Between kernel nodes: 0.142 ms.
- delayed-leaf trace: ok.
  - packed folds and expansion: 1266.148 ms.
  - dense rounds: 995.209 ms.
  - compressed first rounds: 802.239 ms.
  - product tree: 97.315 ms.
  - layer tails: 6.954 ms.
  - final reduction and transcript: 6.742 ms.
  - partial reduction: 0.936 ms.
  - equality weights: 0.417 ms.
  - lookup tables: 0.267 ms.
  - output weights: 0.081 ms.
  - reset and transpose: 0.003 ms.
  - Between kernel nodes: 0.142 ms.

## r25-c7

- baseline: 617.074 ms median, 623.768 ms first, 41480 MiB resident, synthetic input.
- paired-short-columns: 531.648 ms median, 538.582 ms first, 41480 MiB resident, synthetic input, +85.426 ms saved, matching proof.
- baseline trace: ok.
  - compressed first rounds: 225.113 ms.
  - dense rounds: 203.353 ms.
  - packed folds and expansion: 157.563 ms.
  - product tree: 12.182 ms.
  - layer tails: 6.428 ms.
  - final reduction and transcript: 6.162 ms.
  - lookup tables: 4.108 ms.
  - output weights: 0.799 ms.
  - equality weights: 0.514 ms.
  - partial reduction: 0.494 ms.
  - reset and transpose: 0.002 ms.
  - Between kernel nodes: 0.127 ms.
- paired-short-columns trace: ok.
  - dense rounds: 203.429 ms.
  - packed folds and expansion: 157.612 ms.
  - compressed first rounds: 139.855 ms.
  - product tree: 12.190 ms.
  - layer tails: 6.426 ms.
  - final reduction and transcript: 6.163 ms.
  - lookup tables: 4.113 ms.
  - output weights: 0.801 ms.
  - equality weights: 0.514 ms.
  - partial reduction: 0.454 ms.
  - reset and transpose: 0.002 ms.
  - Between kernel nodes: 0.126 ms.

## Baseline trace difference, r25-c7 minus r20-c12

- compressed first rounds: +124.567 ms.
- dense rounds: +46.936 ms.
- packed folds and expansion: +41.551 ms.
- lookup tables: +3.969 ms.
- final reduction and transcript: +0.999 ms.
- output weights: +0.746 ms.
- partial reduction: +0.214 ms.
- equality weights: +0.206 ms.
- layer tails: -0.081 ms.
- between kernel nodes: +0.020 ms.
- product tree: +0.004 ms.
- reset and transpose: -0.000 ms.

## Baseline trace difference, r21-c14 minus r21-c13

- dense rounds: +618.190 ms.
- packed folds and expansion: +453.829 ms.
- compressed first rounds: +400.801 ms.
- product tree: +48.650 ms.
- final reduction and transcript: +0.494 ms.
- partial reduction: +0.341 ms.
- layer tails: +0.067 ms.
- equality weights: +0.037 ms.
- between kernel nodes: +0.011 ms.
- lookup tables: -0.002 ms.
- output weights: +0.000 ms.
- reset and transpose: +0.000 ms.
