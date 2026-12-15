---
id: O0090
from: [I0237, I0238, I0240, O0088, O0089, E02014, E02016, E02017]
keywords: [model registration, Network Volume, H100, startup cost, compressed weights, GGUF, Akita, replay]
---

# Reusing calibration and registration on a different worker

After the worker in [O0089](O0089-maverick-products.md) was deleted, a new Pod mounted the same 300 GB high-performance Network Volume in US-CA-2. The [second read](../../bench/akita-opening-chain/results/maverick-products/restart/volume.json) delivered all 232,134,674,688 original bytes at 5.184 GB/s. Five ordered hashers finished 45.088 s from submission. The public worker archive supplied the expected hashes, pinned calibration and previous registration receipt. No original file was downloaded again.

| Seconds | Full preparation | [Restart](../../bench/akita-opening-chain/results/maverick-products/restart) |
|---|---:|---:|
| Raw read within preparation | 43.687 | 44.781 |
| Preparation including the read | 479.799 | 48.280 |
| Registration | 29.918 | 7.791 |
| Preparation plus registration | 509.717 | 56.071 |
| Inference including projection | 56.636 | 65.807 |
| Conditional opening | 27.608 | 31.674 |
| Online elapsed to proof receipt | 84.331 | 97.638 |
| Worker elapsed including controls | 619.847 | 177.707 |

The [comparison](../../bench/akita-opening-chain/results/maverick-products/compare.log) found identical registered bytes, pin, receipt, predictions, route digest, projected inputs and outputs, sumcheck transcript, model evaluations, response shifts and proof bytes. The [local verifier](../../bench/akita-opening-chain/results/maverick-products/restart-verify.log) again accepted slot 23 and rejected all six invalid Akita cases. The boundary parser rejected the same 216 alterations. The two archived slot packets and external inputs agree byte for byte. They still require the same trusted boundary.

The [restart](../../bench/akita-opening-chain/research/maverick-products/restore.py) inherited exponents from the checked calibration. It recomputed all five original digests. It used 3,690,987,520 scratch bytes to permute the compressed data on the CPU after each extent was hashed. The summed reorder time of 22.839 s overlaps reading. It did not recompute the independent integer hashes. [Registration replay](../../bench/akita-opening-chain/research/volume/registration.py) checked the external key hash, both persisted input hashes, the CPU direct checks and the resulting pin. It spent 4.283 s reading, hashing and feeding the two inputs to the CPU process. No previous proof or request-specific result was fed to the new worker. A different conversion or catalog needs independent validation.

The 9.09-fold reduction applies to the two fixed stages combined. Registration timing in the first run begins after the key marker and includes saving files. Replay begins before receiving the key marker. The comparison changed the worker and two preparation procedures together. It is not an estimate of an isolated CPU/GPU speed ratio. The CPU quotas, PyTorch, CUDA, H100 type and host limits matched. The online duration increased. Of the 9.171 s difference in replay, 8.987 s occurred in the layer-load intervals. The [paired copy tests](../../bench/akita-opening-chain/results/maverick-products/restart/copies.json) alternated order for six W13 polynomials. Two pinned buffers were faster than direct copying in 9/12 and 12/12 pairs, respectively. This samples only selected transfers.

The [accounting record](../../bench/akita-opening-chain/results/volume/attempts.json) includes provisioning through confirmed deletion, which took 676.370 and 228.358 s for the two runs. The volume survived both. The continuing storage charge is separate from GPU time.
